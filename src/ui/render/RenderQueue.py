import os
import threading
from dataclasses import dataclass


@dataclass
class RenderOptions:
    def __init__(
        self,
        inputFile: str,
        outputPath: str,
        videoWidth: int,
        videoHeight: int,
        videoFps: int,
        tilingEnabled: bool,
        tilesize: str,
        videoFrameCount: int,
        backend: str,
        modelScale: int,
        interpolateTimes: int,
        benchmarkMode: bool,
        sloMoMode: bool,
        dyanmicScaleOpticalFlow: bool,
        ensemble: bool,
        interpolateModelFile: str | None = None,
        upscaleModelFile: str | None = None,
        upscaleModelArch: str | None = None,
        deblurModelFile: str | None = None,
        denoiseModelFile: str | None = None,
        decompressModelFile: str | None = None,
        sceneChangeModelFile: str | None = None,
        hdrMode: bool = False,
        startTime: float | None = None,
        endTime: float | None = None,
        isPreview: bool = False,
        overrideUpscaleScale: int | None = None,
        encoderCommand: str | None = None,
        #: The person has already answered "overwrite?" for THIS row's output file. The question belongs where
        #: the output path is decided (the queue add); a row that carries this flag is not asked again at start.
        overwrite_approved: bool = False,
    ):
        self._inputFile = inputFile
        self._outputPath = outputPath
        self._videoWidth = videoWidth
        self._videoHeight = videoHeight
        self._videoFps = videoFps
        self._tilingEnabled = tilingEnabled
        self._tilesize = tilesize
        self._videoFrameCount = videoFrameCount
        self._backend = backend
        self._interpolateModelFile = interpolateModelFile
        self._deblurModelFile = deblurModelFile
        self._upscaleModelFile = upscaleModelFile
        self._upscaleModelArch = upscaleModelArch
        self._denoiseModelFile = denoiseModelFile
        self._decompressModelFile = decompressModelFile
        self._sceneChangeModelFile = sceneChangeModelFile
        self._modelScale = modelScale
        self._interpolateTimes = interpolateTimes
        self._benchmarkMode = benchmarkMode
        self._sloMoMode = sloMoMode
        self._dyanmicScaleOpticalFlow = dyanmicScaleOpticalFlow
        self._ensemble = ensemble
        self._hdrMode = hdrMode
        self._startTime = startTime
        self._endTime = endTime
        self._isPreview = isPreview
        self._overrideUpscaleScale = overrideUpscaleScale
        self._encoderCommand = encoderCommand
        self.overwrite_approved = bool(overwrite_approved)

    @property
    def inputFile(self):
        return self._inputFile

    @inputFile.setter
    def inputFile(self, value: str):
        self._inputFile = value

    @property
    def outputPath(self):
        return self._outputPath

    @outputPath.setter
    def outputPath(self, value: str):
        self._outputPath = value

    @property
    def videoWidth(self):
        return self._videoWidth

    @videoWidth.setter
    def videoWidth(self, value: int):
        self._videoWidth = value

    @property
    def videoHeight(self):
        return self._videoHeight

    @videoHeight.setter
    def videoHeight(self, value: int):
        self._videoHeight = value

    @property
    def videoFps(self):
        return self._videoFps

    @videoFps.setter
    def videoFps(self, value: int):
        self._videoFps = value

    @property
    def tilingEnabled(self):
        return self._tilingEnabled

    @tilingEnabled.setter
    def tilingEnabled(self, value: bool):
        self._tilingEnabled = value

    @property
    def tilesize(self):
        return self._tilesize

    @tilesize.setter
    def tilesize(self, value: str):
        self._tilesize = value

    @property
    def videoFrameCount(self):
        return self._videoFrameCount

    @videoFrameCount.setter
    def videoFrameCount(self, value: int):
        self._videoFrameCount = value

    @property
    def backend(self):
        return self._backend

    @backend.setter
    def backend(self, value: str):
        self._backend = value
    
    @property
    def modelScale(self):
        return self._modelScale
    @modelScale.setter
    def modelScale(self, value: int):
        self._modelScale = value

    @property
    def denoiseModelFile(self):
        return self._denoiseModelFile
    @denoiseModelFile.setter
    def denoiseModelFile(self, value: str):
        self._denoiseModelFile = value
    
    @property
    def decompressModelFile(self):
        return self._decompressModelFile
    @decompressModelFile.setter
    def decompressModelFile(self, value: str):
        self._decompressModelFile = value
    
    @property
    def sceneChangeModelFile(self):
        return self._sceneChangeModelFile
    @sceneChangeModelFile.setter
    def sceneChangeModelFile(self, value: str):
        self._sceneChangeModelFile = value

    @property
    def upscaleModelArch(self):
        return self._upscaleModelArch
    @upscaleModelArch.setter
    def upscaleModelArch(self, value: str):
        self._upscaleModelArch = value

    @property
    def interpolateModelFile(self):
        return self._interpolateModelFile

    @interpolateModelFile.setter
    def interpolateModelFile(self, value: str):
        self._interpolateModelFile = value
    
    @property
    def deblurModelFile(self):
        return self._deblurModelFile
    
    @deblurModelFile.setter
    def deblurModelFile(self, value: str):
        self._deblurModelFile = value

    @property
    def upscaleModel(self):
        return self._upscaleModel

    @upscaleModel.setter
    def upscaleModel(self, value: str):
        self._upscaleModel = value

   
   
    @property
    def interpolateTimes(self):
        return self._interpolateTimes

    @interpolateTimes.setter
    def interpolateTimes(self, value: int):
        self._interpolateTimes = value

    @property
    def benchmarkMode(self):
        return self._benchmarkMode

    @benchmarkMode.setter
    def benchmarkMode(self, value: bool):
        self._benchmarkMode = value

    @property
    def sloMoMode(self):
        return self._sloMoMode

    @sloMoMode.setter
    def sloMoMode(self, value: bool):
        self._sloMoMode = value

    @property
    def dyanmicScaleOpticalFlow(self):
        return self._dyanmicScaleOpticalFlow

    @dyanmicScaleOpticalFlow.setter
    def dyanmicScaleOpticalFlow(self, value: bool):
        self._dyanmicScaleOpticalFlow = value

    @property
    def ensemble(self):
        return self._ensemble

    @ensemble.setter
    def ensemble(self, value: bool):
        self._ensemble = value

    @property
    def upscaleModelFile(self):
        return self._upscaleModelFile

    @upscaleModelFile.setter
    def upscaleModelFile(self, value: str):
        self._upscaleModelFile = value
    
    @property
    def hdrMode(self):
        return self._hdrMode
    @hdrMode.setter
    def hdrMode(self, value: bool):
        self._hdrMode = value
    
    @property
    def startTime(self):
        return self._startTime
    @startTime.setter
    def startTime(self, value: float):
        self._startTime = value

    @property
    def endTime(self):
        return self._endTime
    @endTime.setter
    def endTime(self, value: float):
        self._endTime = value

    @property
    def isPreview(self):
        return self._isPreview
    @isPreview.setter
    def isPreview(self, value: bool):
        self._isPreview = value
    
    @property
    def overrideUpscaleScale(self):
        return self._overrideUpscaleScale
    @overrideUpscaleScale.setter
    def overrideUpscaleScale(self, value: int):
        self._overrideUpscaleScale = value
    
    @property
    def encoderCommand(self):
        return self._encoderCommand
    @encoderCommand.setter
    def encoderCommand(self, value: str):
        self._encoderCommand = value
        
        


from dataclasses import dataclass as _dataclass
from time import monotonic as _monotonic, time as _wallclock


@_dataclass
class JobState:
    """Where one queued job stands: the queue row's progress bar and its hover line come from here.

    Times are kept twice on purpose: `monotonic` for durations (wall-clock jumps must not produce a negative render time)
    and wall clock for "18hr ago" (a monotonic origin means nothing to a human).
    """

    #: `cancelled` is a STOPPED job that is still in the queue: the user's rule (2026-12-03) is that a cancel
    #: keeps the row and it can be put back to work (`requeue_selected`). It is terminal for the pass
    #: (`take_next_pending` takes `pending` only) and it outranks the process's own exit code - a killed render must
    #: not become `done`/`failed` behind the user's back.
    status: str = "pending"          # pending | rendering | done | failed | cancelled
    progress: float | None = None    # 0..1 while rendering, 1.0 when done
    #: Whether THIS attempt has published a value strictly between 0 and 1. A brand-new task starts at
    #: `progress = 0.0`, and the first tick after a pass takes it can still carry the PREVIOUS job's frame count
    #: (the tick reads a status block that has not moved yet), i.e. `1.0` - the next row then painted 100 % before
    #: its own first frame (defect 2, 2026-12-08). A rendering task whose whole share is "complete" before it has
    #: published a single intermediate value is stating the old job's number, not its own, so `update_progress`
    #: refuses that write. Reset by `_mark_rendering_locked`/`requeue_selected`; never written by a reader.
    progress_advanced: bool = False
    added_mono: float | None = None   # when the item entered the queue
    added_wall: float | None = None
    started_mono: float | None = None
    started_wall: float | None = None
    finished_mono: float | None = None
    finished_wall: float | None = None
    source_seconds: float = 0.0      # the input's duration
    #: The resolved (symlink-free) input path, filled lazily by `RenderQueue.row_for_input`'s index build and
    #: never written by a reader of the status. A row's `inputFile` is set at construction and never rewritten
    #: afterwards, so the resolution is a property of the row, not of the moment: resolving it per lookup instead
    #: (the old per-tick queue scan) put an `lstat` chain into ntfs-3g on every 100 ms GUI tick (measured
    #: 2026-12-13: the frozen window's every stack sample sat in `os.path.realpath`).
    resolved_input: str | None = None
    error: str = ""
    #: The rate the PROCESSING CORE published for THIS task - `RenderQueue.update_progress(fps=...)` is its only
    #: writer, and the queue cell, the run card, the log line and the row's summary all read it. The backend measures
    #: it where a frame is actually finished (`RenderVideo._status_snapshot` -> the status block); nothing in the UI
    #: may divide `progress * frames / elapsed` again - that arithmetic is what made the row state 24.6 fps beside a
    #: card stating 24 (defect 3, 2026-12-08).
    fps: float = 0.0
    #: The remaining time the core published, in seconds. Stored beside `fps` for the same reason: one readout, one
    #: writer. `None` while the core has not stated one.
    eta_seconds: float | None = None

    def elapsed(self) -> float:
        """How long THIS task has run: from its own start, to its end while it runs and after it finishes.

        Per task, never per pass: `started_mono` is stamped by `take_next_pending`/`mark_rendering` when this row is
        taken, so the second queued video starts at 0:00:00 instead of inheriting the first one's clock (defect 10).
        """
        if self.started_mono is None:
            return 0.0
        end = self.finished_mono if self.finished_mono is not None else _monotonic()
        return max(0.0, end - self.started_mono)

    def percent(self) -> float:
        """The task's share of its own work, 0..1 - `progress` when known, 0 before the first frame."""
        return max(0.0, min(1.0, float(self.progress or 0.0)))

    def duration(self) -> float:
        """Render time for a finished job, elapsed time for a running one."""
        return self.elapsed()

    def produced_seconds(self) -> float:
        """Media duration produced so far (progress x source duration)."""
        return max(0.0, (self.progress or 0.0)) * self.source_seconds


class RenderQueue:
    """The render queue STORE: the options, the names, their job states, and the render lock.

    Selection is the manager's business now: the page has no Remove / Move Up / Move Down buttons (measured 2026-11-22),
    the actions live in the right-click menu and operate on everything selected - which is what makes a rubber-band
    selection worth having.

    This class owns DATA ONLY. It used to own the visible list too (``qlistwidget``) and write it inside the critical
    section, which forced the thread lock to be re-entrant: a Qt signal fired by ``addItem``/``setItems`` ran on the
    same thread and asked the queue for its rows again. The lock was re-entrant because of the widget, not because the
    data needed it - so the widget is gone and ``_lock`` is a plain ``threading.Lock``. A consumer without a window
    (a control channel, a test, a future service) can build the store and run every mutation.

    A caller that wants the rows on screen hands the store a VIEW. The view implements one hook,
    ``apply(names, selection, current)``, and the store calls it after every mutation - GUI-side add/remove/move/clear
    and render-side take_next_pending/mark_*/update_progress alike - so no caller can forget to repaint. ``selected_rows()``
    and ``select(index)`` are the two reads/moves the store needs back from that view. The app's view is
    ``src.ui.queue.queue_view.QueueView``; a plain list is adapted by ``src.ui.queue.list_view.ListView``. With no view
    the store is still fully usable: every mutation answers what it always answered, and the selection reads empty.

    There is no render lock, and the consumer does not need one: it holds the current
    ``RenderOptions`` object and re-scans the live list by STATUS at every take
    (``take_next_pending``), so a row added, removed or reordered mid-run changes nothing it
    already holds - the next take simply sees the list as it stands at that moment (a row
    removed while rendering is detached and finishes orphaned, harmlessly). ``_lock`` is a
    thread lock. ``queue`` and ``inputNameList`` are written by the GUI thread (add, remove,
    move, clear) and read by the render thread (``take_next_pending``, the job-state writers).
    Every access goes through it: a lock on one side only is the race it exists to prevent.
    It is NOT held while the view is written; the view gets a snapshot after the critical
    section, which is what keeps a widget write off the data lock.

    A locked queue still SCROLLS - the old `disableProcessPage` disabled the whole page, which froze the list
    mid-render, and a log of finished files is exactly what a user scrolls through then.
    """

    def __init__(self, view=None):
        self.queue = []
        self.inputNameList = []  # this list links up 1:1 with the queue, storing input names allow for index searching
        self._view = self._coerce_view(view)
        self._lock = threading.Lock()
        #: The task whose row the pane was last moved to (`follow_current_task`). A key, not an index: the pass pulls
        #: the preview to each NEW task once, so a click on another row during a render is not undone every tick.
        self._followed_task = None
        #: The resolved-input -> row index behind `row_for_input`, plus its membership version. Built lazily from
        #: already-resolved row keys (no filesystem work under the lock), dropped by every mutation that changes
        #: WHO is queued or in WHAT ORDER - the first of two rows for one file wins, as the old linear scan's did,
        #: so a reorder must invalidate too.
        self._identity_index: dict[str, RenderOptions] | None = None
        self._identity_version = 0

    @staticmethod
    def _coerce_view(view):
        """Take a store view as-is, or adapt a plain list surface to the same one hook.

        A view states ``apply``/``selected_rows`` (the store's protocol). An older caller (a test double, a list) only
        knows the ``QListWidget`` spellings; ``ListView`` bridges those without importing Qt, so the store itself still
        has no widget call and runs under an interpreter without PySide6.
        """
        if view is None:
            return None
        if callable(getattr(view, "apply", None)) and callable(getattr(view, "selected_rows", None)):
            return view
        from ..queue.list_view import ListView

        return ListView(view)

    def set_view(self, view) -> None:
        """Attach the GUI view (the page builds it once its table exists)."""
        self._view = self._coerce_view(view)

    def list_widget(self):
        """The model's own list surface, for the row source that binds it (`QueueRowSource`)."""
        view = self._view
        getter = getattr(view, "list_widget", None)
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception:                # pragma: no cover - a view torn down under a row source
            return None

    def sync(self) -> None:
        """Publish the current rows through the view's one hook (idempotent; the add path calls it)."""
        with self._lock:
            names = list(self.inputNameList)
        self._publish(names)

    def get_names(self) -> list[str]:
        """A copy of the visible names, taken under the lock (the queued view reads the latest, not a stale payload)."""
        with self._lock:
            return list(self.inputNameList)

    def _publish(self, names, selection=None, current=None) -> None:
        """Hand a snapshot to the view OUTSIDE the data lock - the only write path to a widget."""
        view = self._view
        if view is None:
            return
        apply = getattr(view, "apply", None)
        if not callable(apply):
            return
        apply(list(names), selection, current)

    def add(self, renderable: RenderOptions):
        """Append a row. Allowed while a pass runs: that is what "add to the queue during a render" is."""
        with self._lock:
            self._ensure_state(renderable)
            self._stamp_added(renderable)
            self.queue.append(renderable)
            self.inputNameList.append(renderable.inputFile)
            self._invalidate_identity_locked()
            names = list(self.inputNameList)
        self._publish(names)

    def add_many(self, renderables) -> None:
        """Append a whole batch in ONE write - the batch add's rebuild, not one per file.

        `add` per file rebuilds every row of the table for every inserted name (`RenderQueueTable.insertItem` ->
        `set_names` -> `_set_jobs`, which destroys and recreates the rows), so a folder of N files paid N rebuilds of a
        growing list - about N^2/2 row widgets. Measured 2026-12-10 on a leased display: 300 files took 219.76 s for
        that reason (`getCurrentRenderOptions` was 0.14 ms a file, `derivedOutputFile` 0.02 ms). One append here is one
        rebuild, and the rows are the same rows `add` makes.
        """
        # `1` is `getCurrentRenderOptions`'s refusal sentinel, never a row.
        rows = [row for row in (renderables or ()) if row is not None and not isinstance(row, int)]
        if not rows:
            return
        with self._lock:
            for renderable in rows:
                self._ensure_state(renderable)
                self._stamp_added(renderable)
                self.queue.append(renderable)
                self.inputNameList.append(renderable.inputFile)
            self._invalidate_identity_locked()
            names = list(self.inputNameList)
        self._publish(names)

    def addToStart(self, renderable: RenderOptions):
        """Insert a row at the top. Also allowed mid-run: the next ``take_next_pending`` picks it up first."""
        with self._lock:
            self._ensure_state(renderable)
            self._stamp_added(renderable)
            self.queue.insert(0, renderable)
            self.inputNameList.insert(0, renderable.inputFile)
            self._invalidate_identity_locked()
            names = list(self.inputNameList)
        self._publish(names)

    @staticmethod
    def _ensure_state(renderable: RenderOptions) -> None:
        """Give the row its job state (and the source duration the hover line reads) - once."""
        if getattr(renderable, "state", None) is None:
            renderable.state = JobState(source_seconds=float(getattr(renderable, "videoFrameCount", 0) or 0)
                                        / max(1.0, float(getattr(renderable, "videoFps", 1) or 1)))

    @staticmethod
    def _stamp_added(renderable: RenderOptions) -> None:
        """Record when the item entered the queue - once. `started_*`/`finished_*` already live on `JobState`; this is
        the only moment the queue knows and the job does not, so it is stamped here and never overwritten (a re-add
        of an item that carries a state keeps the arrival it already reported)."""
        state = getattr(renderable, "state", None)
        if state is None or getattr(state, "added_wall", None) is not None:
            return
        state.added_mono = _monotonic()
        state.added_wall = _wallclock()

    def clear(self):
        with self._lock:
            self._followed_task = None
            self.queue.clear()
            self.inputNameList.clear()
            self._invalidate_identity_locked()
            names = list(self.inputNameList)
        self._publish(names, selection=[], current=-1)

    def getQueue(self) -> list[RenderOptions]:
        """A COPY of the rows, taken under the lock.

        Callers walk it while the render thread may be taking the next row, so handing out the live list would let a
        snapshot be built from a list that changed mid-iteration. The queue's own methods are the only writers.
        """
        with self._lock:
            return list(self.queue)

    @staticmethod
    def _resolve_path(path) -> str:
        """`os.path.realpath` that cannot raise: the raw path is its own fallback."""
        text = str(path or "")
        try:
            return os.path.realpath(text)
        except Exception:
            return text

    @staticmethod
    def _row_identity(renderable: RenderOptions) -> str:
        """The row's resolved input, resolved ONCE and remembered on its `JobState`.

        The one write of `resolved_input` outside `_ensure_state`; a row whose state predates the field (a
        hand-built double that reached the store without `add`) resolves here and is remembered the same way.
        """
        state = getattr(renderable, "state", None)
        cached = getattr(state, "resolved_input", None) if state is not None else None
        if cached:
            return str(cached)
        resolved = RenderQueue._resolve_path(getattr(renderable, "inputFile", ""))
        if state is not None:
            try:
                state.resolved_input = resolved
            except Exception:
                pass
        return resolved

    def _invalidate_identity_locked(self) -> None:
        """Drop the resolved-input index. Caller holds `_lock` (every membership/order mutation does)."""
        self._identity_version += 1
        self._identity_index = None

    def row_for_input(self, raw_path: str) -> RenderOptions | None:
        """The queued row whose INPUT is `raw_path`, by resolved path - or None.

        The identity the page's tick used to re-derive by walking `getQueue()` and resolving every row's path
        (measured 2026-12-13: that scan, repeated several times per 100 ms tick over NTFS-FUSE paths, saturated
        the GUI thread and froze the window while the render finished behind it). The index is built ONCE per
        membership version from keys resolved at build time - all filesystem work happens outside `_lock`, and a
        version that moved during the build discards it and rebuilds rather than publishing a stale map.
        Two rows for one file: the first queued wins, the answer the linear scan always gave.
        """
        resolved = self._resolve_path(raw_path)
        if not resolved:
            return None
        while True:
            with self._lock:
                index = self._identity_index
                version = self._identity_version
                rows = list(self.queue) if index is None else []
            if index is not None:
                return index.get(resolved)
            built: dict[str, RenderOptions] = {}
            for renderable in rows:
                key = self._row_identity(renderable)
                if key and key not in built:
                    built[key] = renderable
            with self._lock:
                if self._identity_version != version:
                    continue            # membership moved under the build: rebuild against the new snapshot
                self._identity_index = built
                return built.get(resolved)

    def pending_jobs(self) -> list[RenderOptions]:
        """Jobs still to render - a finished row stays in the list as history, it is not run again.

        A one-shot snapshot, kept for callers that want the whole set (counts, tests). The render pass does NOT use
        it: it takes one row at a time with `take_next_pending`, so a row added mid-run is seen.
        """
        with self._lock:
            return [item for item in self.queue
                    if getattr(getattr(item, "state", None), "status", "pending") == "pending"]

    def preflight_extra_frames(self, current: RenderOptions) -> int:
        """Pending frames after `current` that share its engine (same model/resolution/tiling).

        Read under the queue lock so a concurrent add/remove cannot race the preflight estimate. Rows that share no
        upscale/restoration model return 0.
        """
        from .preflight_queue import shared_engine_pending_frames

        with self._lock:
            rows = list(self.queue)
        return shared_engine_pending_frames(current, rows)

    def take_next_pending(self) -> RenderOptions | None:
        """The next row still to render, marked `rendering`, or None when nothing is pending.

        The scan, the check and the mark are ONE critical section: two consumers cannot take the same row, and a row
        appended while the pass runs is seen by the next call (there is no snapshot to go stale). A row removed
        before its turn is simply no longer in the list, so it is not resurrected; a row removed while it is being
        rendered is detached from the list but keeps rendering - its own `mark_finished` then writes to a state no row
        shows, which is harmless.
        """
        with self._lock:
            for renderable in self.queue:
                if getattr(getattr(renderable, "state", None), "status", "pending") == "pending":
                    self._mark_rendering_locked(renderable)
                    names = list(self.inputNameList)
                    break
            else:
                return None
        self._publish(names)
        return renderable

    def _mark_rendering_locked(self, renderable: RenderOptions) -> None:
        """`mark_rendering`'s body, for callers already holding `_lock`."""
        state = getattr(renderable, "state", None)
        if state is None:
            return
        state.status = "rendering"
        state.progress = 0.0
        state.progress_advanced = False
        state.fps = 0.0
        state.eta_seconds = None
        state.started_mono = _monotonic()
        state.started_wall = _wallclock()
        state.finished_mono = None
        state.finished_wall = None

    def mark_rendering(self, renderable: RenderOptions) -> None:
        with self._lock:
            self._mark_rendering_locked(renderable)
            names = list(self.inputNameList)
        self._publish(names)
        # A row taken from outside the pass (the capture channel's `job:start`) is the current task from here on.
        self.follow_current_task()

    def update_progress(self, renderable: RenderOptions, fraction: float | None = None, *,
                        fps: float | None = None, eta_seconds: float | None = None) -> None:
        """Write the live numbers of one task: its share, the core's rate and the core's remaining time.

        One write site for everything a rendering row/ card / log states (defect 3): the tick hands over the numbers
        it read from the render-status block, and the readers only read them back. `fps`/`eta_seconds` are optional
        so an older caller that states only the fraction (the capture channel's `progress:` verb, a test) keeps
        working - but a caller that HAS the core's rate must pass it here instead of letting anyone recompute it.
        """
        with self._lock:
            state = getattr(renderable, "state", None)
            if state is None or state.status != "rendering":
                return
            if fraction is not None:
                fraction = max(0.0, min(1.0, float(fraction)))
                # A fresh attempt that has never published an intermediate value cannot be at 100 %: the first tick
                # after the pass takes a row can still read the PREVIOUS job's finished status block, whose frame
                # count over this job's denominator is `1.0`. Refusing that ONE shape is what stops the next video
                # painting 100 % before its own first frame (defect 2, 2026-12-08). Once this task has reported
                # anything strictly between 0 and 1, a real 1.0 (backend finalising) lands normally.
                if fraction >= 1.0 and not getattr(state, "progress_advanced", False):
                    fraction = None
                else:
                    if 0.0 < fraction < 1.0:
                        state.progress_advanced = True
                    state.progress = fraction
            if fps is not None:
                state.fps = max(0.0, float(fps))
            if eta_seconds is not None:
                state.eta_seconds = max(0.0, float(eta_seconds))
            names = list(self.inputNameList)
        # The pane follows the task that is current (defect 1): this is the GUI-thread tick, the only place the pane may
        # be moved from. Done outside the lock, and the row repaint is the same view hook every other mutation uses.
        self._publish(names)
        self.follow_current_task()

    def current_task(self) -> RenderOptions | None:
        """The row the pass is rendering now, or None while nothing is."""

        with self._lock:
            for renderable in self.queue:
                state = getattr(renderable, "state", None)
                if getattr(state, "status", "pending") == "rendering":
                    return renderable
            return None

    def current_task_state(self) -> JobState | None:
        """The state the run card describes: the task in flight, else the one that finished last.

        The card keeps a finished job's numbers (measured 2026-12-02) while stating the LIVE task's while one runs.
        Both answers are one object - the job's own `JobState`, whose `fps` and `elapsed()` are per task - so the
        card, the row and the log cannot describe two different moments of the same render.
        """
        with self._lock:
            finished = None
            for renderable in self.queue:
                state = getattr(renderable, "state", None)
                if state is None:
                    continue
                status = getattr(state, "status", "pending")
                if status == "rendering":
                    return state
                if status in ("done", "failed", "cancelled") and state.finished_mono is not None:
                    if finished is None or state.finished_mono > finished.finished_mono:
                        finished = state
            return finished

    def follow_current_task(self) -> int | None:
        """Make the row being rendered the CURRENT row, once per task; answer the row moved to, or None.

        The preview follows `currentRowChanged` (the queue pane's own open path), so "select the task that is
        current" IS "show its video in the preview". Called on the GUI tick via `update_progress`; the key is
        `(row, start)` so the pass pulls the pane to each new task exactly once and a click on another row during a
        render is respected until the next task starts. A row that is already current is not re-selected: the list
        announces a change only on a real move, and a re-emit would make the pane seek.
        """
        with self._lock:
            index = -1
            key = None
            for row, renderable in enumerate(self.queue):
                state = getattr(renderable, "state", None)
                if getattr(state, "status", "pending") == "rendering":
                    index = row
                    key = (row, getattr(state, "started_mono", None))
                    break
        if index < 0 or key == self._followed_task:
            return None
        self._followed_task = key
        view = self._view
        select = getattr(view, "select", None)
        if not callable(select):
            return None
        try:
            return select(index)
        except Exception:                # pragma: no cover - a view without a usable selection
            return None

    def mark_finished(self, renderable: RenderOptions, *, ok: bool = True, error: str = "") -> None:
        with self._lock:
            state = getattr(renderable, "state", None)
            if state is None:
                return
            if getattr(state, "status", "") == "cancelled":
                # A CANCELLED job's process ends too (SIGTERM looks like a clean exit to `userKilled`), and the end of
                # a job must not turn the user's cancel into `done` - the row stays cancelled until it is re-queued.
                state.finished_mono = _monotonic()
                state.finished_wall = _wallclock()
                return
            state.status = "done" if ok else "failed"
            state.progress = 1.0 if ok else state.progress
            state.finished_mono = _monotonic()
            state.finished_wall = _wallclock()
            state.error = str(error)
            names = list(self.inputNameList)
        self._publish(names)

    def mark_cancelled(self, renderable: RenderOptions) -> None:
        """A STOPPED job's row: `cancelled`, never `done` and never `failed`.

        The transport's cross stops a pass without cancelling the row first, and the exit code alone cannot say
        "the person stopped it": with `ok` reading only the code + the backend's broken-pipe line, that row became
        `failed` (a failure it was not), and with the pass verdict saying "a stop is not a failure" it became `done`
        - "finished at 4% of its frames" (measured 2026-12-12 on the user's run). A stop is its own terminal
        state: the numbers it reached stay, and `requeue_selected` puts it back.
        """
        with self._lock:
            state = getattr(renderable, "state", None)
            if state is None:
                return
            state.status = "cancelled"
            state.finished_mono = _monotonic()
            state.finished_wall = _wallclock()
            names = list(self.inputNameList)
        self._publish(names)

    def selectedRows(self) -> list[int]:
        view = self._view
        getter = getattr(view, "selected_rows", None)
        if not callable(getter):
            return []
        try:
            return list(getter())
        except Exception:                # pragma: no cover - a view without a usable selection
            return []

    def cancel_selected(self) -> int:
        """Mark the selected pending/rendering rows CANCELLED - the rows STAY in the queue (measured 2026-12-03).

        Cancelling a row used to delete it when it had not started yet and leave a running one to end as `done`, so
        neither could be rendered again. A cancelled row is terminal for the pass, keeps its place and its numbers,
        and `requeue_selected` puts it back.
        """
        selection = self.selectedRows()
        with self._lock:
            rows = sorted({row for row in selection if 0 <= row < len(self.queue)})
            cancelled = 0
            for row in rows:
                state = getattr(self.queue[row], "state", None)
                if state is None or getattr(state, "status", "pending") not in ("pending", "rendering"):
                    continue
                state.status = "cancelled"
                state.finished_mono = _monotonic()
                state.finished_wall = _wallclock()
                state.error = ""
                cancelled += 1
            names = list(self.inputNameList)
        if cancelled:
            self._publish(names, selection)
        return cancelled

    def requeue_selected(self) -> int:
        """Put the selected CANCELLED/FAILED rows back into the pass: `pending`, no leftovers of the old run.

        The row keeps its place in the queue; the next `take_next_pending` picks it. Progress, error and the run's
        clock are cleared, so the row reads "Not yet started" again instead of a half-finished bar.
        """
        selection = self.selectedRows()
        with self._lock:
            rows = sorted({row for row in selection if 0 <= row < len(self.queue)})
            requeued = 0
            for row in rows:
                state = getattr(self.queue[row], "state", None)
                if state is None or getattr(state, "status", "pending") not in ("cancelled", "failed"):
                    continue
                state.status = "pending"
                state.progress = None
                state.progress_advanced = False
                state.error = ""
                state.started_mono = None
                state.started_wall = None
                state.finished_mono = None
                state.finished_wall = None
                state.fps = 0.0
                state.eta_seconds = None
                requeued += 1
            names = list(self.inputNameList)
            if requeued:
                self._followed_task = None
        if requeued:
            self._publish(names, selection)
        return requeued

    @staticmethod
    def _is_rendering(item) -> bool:
        return getattr(getattr(item, "state", None), "status", "pending") == "rendering"

    def removeSelected(self) -> int:
        """Remove every selected row (descending, so the indices stay valid); returns how many went.

        The rendering row is never removed - it can be paused or cancelled, not deleted
        under its own pass; in a mixed selection it simply stays while the others go.
        Removing pending rows mid-run is safe: the consumer holds the current row object
        and re-scans by status at the next take.
        """
        selection = self.selectedRows()
        with self._lock:
            rows = sorted(
                {row for row in selection
                 if 0 <= row < len(self.queue) and not self._is_rendering(self.queue[row])},
                reverse=True)
            if not rows:
                return 0
            first = min(rows)
            for row in rows:
                del self.queue[row]
                del self.inputNameList[row]
            self._invalidate_identity_locked()
            names = list(self.inputNameList)
            current = max(0, min(first, len(self.inputNameList) - 1))
        self._publish(names, selection=[], current=current)
        return len(rows)

    def moveSelected(self, direction: str = "up") -> bool:
        """Move the selected rows one place (a block moves as a block); returns True when anything moved."""
        selection = self.selectedRows()
        with self._lock:
            rows = sorted({row for row in selection if 0 <= row < len(self.queue)})
            if not rows or any(self._is_rendering(self.queue[row]) for row in rows):
                return False  # the rendering row is anchored while its pass runs
            selected = set(rows)
            moved = False
            # Ascending for up, descending for down: each row checks the neighbour it is moving towards, so a selected
            # block slides together instead of collapsing into one row.
            order = rows if direction != "down" else list(reversed(rows))
            for row in order:
                target = row + 1 if direction == "down" else row - 1
                if target < 0 or target >= len(self.queue) or target in selected:
                    continue
                self.queue[row], self.queue[target] = self.queue[target], self.queue[row]
                self.inputNameList[row], self.inputNameList[target] = (
                    self.inputNameList[target],
                    self.inputNameList[row],
                )
                selected.discard(row)
                selected.add(target)
                moved = True
            if not moved:
                return False
            self._invalidate_identity_locked()
            order_after = sorted(selected)
            names = list(self.inputNameList)
        self._publish(names, order_after, current=order_after[0])
        return True

    # -- the QListWidget-era names this manager answers (the toolkit control keeps the same calls) ------

    def move_rows_to(self, rows, target: int) -> bool:
        """Move `rows` as ONE block so that it lands at `target` - an insertion slot in the CURRENT order.

        The menu's Move Up/Down steps the selected block by one place; this is a drag's landing, where the distance is
        whatever the pointer covered. `target` follows the list's own convention: `0` puts the block in front of the
        first row and `len(queue)` behind the last one, and a slot inside the block's own span changes nothing (the
        rows are already there).
        """
        with self._lock:
            total = len(self.queue)
            rows = sorted({int(row) for row in (rows or ()) if 0 <= int(row) < total})
            if not rows or any(self._is_rendering(self.queue[row]) for row in rows):
                return False  # the rendering row is anchored while its pass runs
            target = max(0, min(int(target), total))
            block = set(rows)
            if block == set(range(int(rows[0]), int(rows[-1]) + 1)) and int(rows[0]) <= target <= int(rows[-1]) + 1:
                return False
            carried = [self.queue[row] for row in rows]
            carried_names = [self.inputNameList[row] for row in rows]
            rest = [item for index, item in enumerate(self.queue) if index not in block]
            rest_names = [item for index, item in enumerate(self.inputNameList) if index not in block]
            # `target` counts rows in the CURRENT order, and the rows above the landing travel with the block - they
            # are not in `rest`, so each one shortens the insertion point by one.
            insert_at = max(0, min(len(rest), target - sum(1 for row in rows if row < target)))
            self.queue[:] = rest[:insert_at] + carried + rest[insert_at:]
            self.inputNameList[:] = rest_names[:insert_at] + carried_names + rest_names[insert_at:]
            self._invalidate_identity_locked()
            landed = list(range(insert_at, insert_at + len(carried)))
            names = list(self.inputNameList)
        self._publish(names, landed, current=landed[0])
        return True


def batch_add_message(added: int, *, total: int | None = None) -> str:
    """The ONE thing a folder add says: "Added X of Y to the queue".

    Nothing else belongs here. The report used to carry the skipped and unread files too, and that turned one press into
    a wall of counts that read as a malfunction: "1 already in the queue" beside a queue that stood empty, and a list of
    names the person had already been told about when the folder was LOADED (reported 2026-12-10). Which files the read
    refused belongs to the read's own notice - that is the moment they are refused - and a row that was already queued
    simply is not a second row.
    """
    from ..text import i18n

    try:
        count = max(0, int(added))
    except (TypeError, ValueError):
        count = 0
    try:
        batch = int(total) if total is not None else 0
    except (TypeError, ValueError):
        batch = 0

    if count and batch:
        return i18n.trf("Added {added} of {total} to the queue", added=count, total=batch)
    if count:
        return i18n.trf("Added {added} to the queue", added=count)
    return i18n.trf("Nothing added")
