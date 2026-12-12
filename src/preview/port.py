"""`PreviewHostPort` - the one named surface through which the previewer reads the page and reports back.

Why this file exists. `src/preview` was a package of collaborators on one owner object: every controller took the tab
and read it **by name** - 181 `getattr(host|page|tab|self._host, "<field>")` reads over 87 distinct page fields, plus
the page methods it called back (the `REPORTS` list below). Nothing in the tree said which of those reads the
previewer was allowed to make, so the boundary was whatever the last commit happened to write.

The rules this module establishes, both enforced by `tests/contracts/test_preview_boundary.py`:

1. **Reading the page goes through this class.** A preview module that needs a page fact calls a method here. The
   modules that have not moved yet are listed in `ALLOWED_PAGE_READS`; the list is **shrink-only** - an entry that
   names a read its module no longer makes fails the build, and a read from a module that has no entry fails it too.
2. **Every method here is live or it goes.** `READS` names the page facts the port answers; `REPORTS` names the page
   methods the previewer calls back. The contract test derives both from the tree and fails on a method with no caller,
   because a surface nobody uses is a surface that drifts (BlinkTable's `TilePolicy`: 10 fields, 7 unread).

The port is an ADAPTER, not a base class: the page is not required to inherit it. That keeps the harness doubles that
build a page with `object.__new__(ProcessTab)` (or a `SimpleNamespace` carrying only the fields a body reads) working,
because each method reads the same field, with the same default, that the call site used to read.
"""

from __future__ import annotations

__all__ = ["ALLOWED_PAGE_READS", "READS", "REPORTS", "PreviewHostPort"]


#: Page methods the previewer calls back (the "report" half of the surface). Derived from the tree: every entry is a
#: call the package makes on its host today - through `self._host` in a controller, or through the `page`/`tab`
#: parameter in a use case - and the contract test fails as soon as one loses its last caller, so the list cannot
#: grow a method nobody uses.
REPORTS: tuple[str, ...] = (
    "_clip_duration", "_commit_result", "_compare_fill_note_arrival", "_compare_fps", "_compare_lead",
    "_compare_playhead", "_compare_source_path", "_display_chain", "_ensure_live_tail",
    "_live_produced_fraction", "_live_timeline", "_log_queue_compare_no_result", "_log_source_crop_unknown",
    "_next_result_generation", "_on_original_requested", "_on_preview_pause_toggled", "_open_source_decoder",
    "_pane_display_box", "_press_session", "_preview_session", "_push_preview_state", "_queue_owns_pane",
    "_queue_pane_shows_result", "_request_display_seek", "_restoreQueueAfterPreview",
    "_resume_tail_at_the_pane", "_shadow_loan_closed", "_show_unprocessed", "_source_fill",
    "_source_tolerance", "_start_live_tail",
    "_start_preview_playback", "_stop_live_tail", "_sync_compare_source", "_sync_preview_transport",
    "_update_display_wanted", "clear_pane", "clip_duration", "close_playback",
    "compare_mode_active", "facts",
    "follow_source", "forget_source_crop", "generation", "hold_render", "item_is_the_job", "mint_generation",
    "new_decoder", "observe", "observe_owner", "observe_painted", "observe_source_opened", "open_playback",
    "open_source_decoder", "pane", "pane_box", "pause", "paused", "produced_fraction", "push_state",
    "queue_jobs", "render_head", "repaint_owner", "request_seek", "reset_press", "selection", "show_item",
    "show_picture", "shown_time", "sink_accepts", "sink_source", "source_name", "stop_playback_tail",
    "stop_source_decoder", "sync_transport", "update_wanted", "wire_strip",
)

#: Page facts the port answers. Each is a method on `PreviewHostPort` below; the contract test fails on a name with no
#: implementation and on an implementation nobody calls.
READS: tuple[str, ...] = (
    "compare_playhead",
    "ensure_host",
    "generation",
    "mark_producers",
    "minted",
    "playhead",
    "preview_label",
    "pass_failures",
    "render_options",
    "return_codes",
    "source_register",
    "clear_seek_generation",
)

#: The shrink-only allowlist: preview module path -> the page fields it may still read with `getattr`.
#:
#: This is the measured inventory at the boundary wave (2026-12-11), minus the modules that moved onto the port in the
#: same wave (`compare`, `host`, `use_cases.job`, `use_cases.modes`) and minus the render job, which left the package
#: for `src/jobs/`. Delete an entry in the same commit that removes its last read; the contract test fails both on a
#: read from an unlisted module and on a listed name the module no longer reads.
#:
#: `inputs.py` is the one entry that is permanent by design: `inputs_of(page)` IS the adapter that freezes the page's
#: facts into `PreviewInputs`, so it is where reading many page fields is the module's purpose.
ALLOWED_PAGE_READS: dict[str, frozenset[str]] = {
    "src.preview.backends": frozenset({
        "_clip_duration", "_live_produced_fraction", "_on_preview_seek", "_press_session", "_preview_paused",
        "_preview_playhead", "_preview_session_existing", "_queue_pane_playhead", "_request_display_seek",
        "_set_preview_paused", "currentRenderOptions", "fps",
    }),
    "src.preview.display_bridge": frozenset({
        "START_LOAN_RETRY_S", "_admit_picture", "_decide_frame", "_press", "_preview_paused",
        "_refuse_picture", "_result_generation", "_seek_pressed_at", "_shadow_loan_asked",
        "_write_display_wanted", "commit",
        "currentFrame", "page_handles", "pane_visible", "paused",
    }),
    "src.preview.file_bridge": frozenset({
        "_live_tail", "_pane_frame_stats", "_press_session", "_preview_duration", "_preview_paused",
        "_preview_playhead", "_result_generation", "_source_paint_pair", "commit_planes", "currentFrame",
        "max_value", "page_handles", "pane", "paused", "produced_fraction", "renderProcess", "wire_strip",
    }),
    "src.preview.inputs": frozenset({
        "__dict__", "_display", "_display_seek_pending", "_feed", "_live_tail", "_pane_panning",
        "_preview_decoder", "_preview_paused", "_queue_pane_decoder", "_queue_pane_input",
        "_queue_pane_output", "_queue_pane_owns", "_queue_pane_path", "currentRenderOptions", "isPreview",
        "page_handles", "renderProcess",
    }),
    "src.preview.use_cases.present": frozenset({
        "_compare_ask_seen", "_compare_gap_generation", "_compare_gap_seen", "_pair_gap_seen",
        "_preview_playhead", "_result_generation", "_sink", "_source_decoder", "_source_last_arrival_mono",
        "_source_last_ask_mono", "_source_register", "_source_tolerance", "page_handles", "sink_source",
    }),
    "src.preview.use_cases.seek": frozenset({
        "_display", "_live_produced_fraction", "_live_tail", "_press", "_preview_decoder",
        "_preview_duration", "_preview_paused", "_preview_playback_path", "_preview_playhead",
        "_queue_item_is_the_job", "_queue_pane_decoder", "_queue_pane_output", "_queue_pane_path",
        "_display_seek_pending", "_queue_pane_position", "_seek_fast_frame", "_seek_generation", "_seek_pressed_at",
        "_shadow_loan_asked", "_shadow_loan_closed", "_shadow_observe", "_source_fill", "_write_display_wanted",
        "currentFrame", "fps",
        "isPreview", "max_value",
        "page_handles", "renderProcess", "videoFrameCount",
    }),
    "src.preview.use_cases.supply": frozenset({
        "_compare_fill_stats", "_compare_source_path", "_log_queue_compare_no_result", "_preview_paused",
        "_queue_owns_pane", "_queue_pane_input", "_queue_pane_shows_result", "_result_generation",
        "_source_decoder", "_source_fill_gave_up", "_source_fill_last", "_source_fill_pending",
        "_source_fill_tries", "_source_register", "_source_warm_tried", "currentRenderOptions", "isPreview",
        "page_handles", "paused",
    }),
    "src.preview.use_cases.transport": frozenset({
        "_compare_ask_generation", "_compare_playhead", "_compare_watch", "_compare_watch_at",
        "_drain_register_trace", "_live_tail", "_playback_tail", "_preview_controller", "_preview_decoder",
        "_queue_pane_decoder", "_result_generation", "_source_crop", "_source_crop_for_pane",
        "_source_decoder", "_source_register", "_source_tolerance", "currentRenderOptions", "isPreview",
        "page_handles",
    }),
}

class PreviewHostPort:
    """The page, as the previewer is allowed to see it: one method per fact, same defaults as the old call sites."""

    def __init__(self, host) -> None:
        self._host = host

    # -- the clock the pane stands on ---------------------------------------------------------------

    def playhead(self) -> float:
        """The page's transport position in content seconds (`0.0` when it names none)."""
        reader = getattr(self._host, "_preview_playhead", 0.0)
        try:
            return float(reader or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def compare_playhead(self) -> float | None:
        """The compare's own playhead when the page exposes one, else `None` (the fallback ladder's second step)."""
        reader = getattr(self._host, "_compare_playhead", None)
        if not callable(reader):
            return None
        try:
            return float(reader())
        except Exception:
            return None

    # -- the result epoch ----------------------------------------------------------------------------

    def generation(self) -> int:
        """The current result generation - the number every producer stamps its pictures with.

        The FIELD, never the host's `generation()` method: `RenderJobController.generation()` mints through
        `use_cases.job.next_result_generation`, which asks this port for the epoch - preferring the method here made
        that pair recurse (caught by `tests/video/test_display_wiring.py` before the wave landed).
        """
        return int(getattr(self._host, "_result_generation", 0) or 0)

    def minted(self, value: int) -> int:
        """Write the new generation back. The port is the only place that spells the page's field."""
        self._host._result_generation = int(value)
        return int(value)

    def mark_producers(self, serial: int) -> None:
        """Stamp every producer instance the page is CURRENTLY painting from with the new epoch (wave W2).

        A mint is the page's statement that pictures produced from now on belong to a new epoch. The instances that
        may produce those pictures are exactly the ones the page holds - the live tail, the finished file's decoder
        and the queue item's decoder - and each carries the stamp its frames travel with (`produced_epoch`). An
        instance the page has REPLACED is not in these fields any more, so it is never re-stamped: its queued frames
        keep the epoch they were produced under and are refused by the producer's own gate and by the sink, which is
        the whole point of the stamp (`producer-surface.md` section D, D1).

        The POSTER is deliberately not here: its epoch is captured when its decode is REQUESTED, so a cached frame
        decoded for an older epoch can never be re-shown under a newer one (`PreviewSink.ensure_poster`).
        """
        stamp = int(serial)
        for holder in (getattr(self._host, "_live_tail", None),
                       getattr(self._host, "_preview_decoder", None),
                       getattr(self._host, "_queue_pane_decoder", None)):
            if holder is not None:
                try:
                    holder.produced_epoch = stamp
                except Exception:
                    pass

    def source_register(self):
        """The page's compare register, or `None` when the page carries none (a hand-built harness page)."""
        return getattr(self._host, "_source_register", None)

    # -- the job's own facts -------------------------------------------------------------------------

    def return_codes(self) -> tuple:
        """The finished pass's exit codes (`()` when no job ran)."""
        return tuple(getattr(self._host, "return_codes", ()) or ())

    def pass_failures(self) -> tuple:
        """The failure lines the finished pass recorded (`()` when it recorded none).

        The job controller's own record (`render_job`'s `_render_failures`, cleared at every start). The pane's
        hand-over asks it because a backend that printed `Error ...` and exited 0 did not process the clip: the
        exit code alone would hand a broken output to the pane.
        """
        return tuple(getattr(self._host, "_render_failures", ()) or ())

    def render_options(self):
        """The options the running pass was started with (`None` before a job)."""
        return getattr(self._host, "currentRenderOptions", None)

    # -- the pane widget and the presenter ------------------------------------------------------------

    def preview_label(self):
        """The pane widget the page put in `ProcPageHandles.previewLabel`, or `None`."""
        handles = getattr(self._host, "page_handles", None)
        proc = getattr(handles, "proc", None)
        return getattr(proc, "previewLabel", None)

    # -- presenter wiring ----------------------------------------------------------------------------

    def ensure_host(self):
        """The page's `_ensure_host`, when it has one (the shipped page does; a field bag does not)."""
        setter = getattr(self._host, "_ensure_host", None)
        return setter if callable(setter) else None

    def clear_seek_generation(self) -> None:
        """Forget the display seek epoch on the page - a press ended, so its generation is stale."""
        self._host._seek_generation = None
