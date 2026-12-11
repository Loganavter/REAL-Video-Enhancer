STATUS: done
PR: none (supervisor opens PRs)
TESTS:
- `QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 python3 -m pytest tests/preview tests/contracts -q -o addopts="" -p no:cacheprovider`
  -> 733 passed / 4 skipped (baseline tree: 721 / 4). The 12 new: 6 baselines + 6 ask/moment.
- `... python3 -m pytest tests -q -o addopts="" -p no:cacheprovider` -> **3309 passed / 66 skipped / 1 xfailed**
  (baseline `0ed74f1a`: 3294 / 65 / 1; +16 collected = 16 new tests, +15 passed and +1 skipped - see DEVIATIONS 4).
- Red-before, run with the 0ed74f1a src restored on top of the new tests (`git checkout 0ed74f1a -- src/preview/engine.py
  src/preview/display_bridge.py src/preview/use_cases/seek.py src/preview/use_cases/transport.py
  src/ui/tabs/ProcessTab.py src/preview/widgets/video_preview.py`, then `git checkout HEAD -- .`):
  * `test_preview_ask.py::test_a_cleared_ask_closes_the_engine_loan` -> AssertionError at test_preview_ask.py:118
    ("the page closed its ask and the engine kept its copy"), `assert True is False`.
  * `test_preview_ask.py::test_a_new_jobs_loan_closes_the_previous_ask` -> AssertionError, `assert True is False`.
  * `test_preview_ask.py::test_a_transport_toggle_closes_both_copies` -> AssertionError, `assert True is False`.
  * `test_preview_ask.py::test_a_second_close_is_harmless_and_leaves_both_copies_closed` -> AssertionError, `assert True is False`.
  * `test_preview_ask.py::test_a_closed_ask_does_not_refuse_the_next_streaming_frame` -> AssertionError
    ("a closed ask answered the next streaming frame as 'seek'"), `assert 'seek' == 'held'`.
  * `test_preview_moment.py::test_the_page_marker_reads_the_pane_not_the_producer` -> AssertionError
    ("the page moved its marker to a moment the pane refused"), at test_preview_moment.py:236.
  * `test_preview_moment.py::test_the_page_passes_the_cadence_the_pane_has_now_not_the_ones_its_ask_named` ->
    AssertionError ("the engine answered False with the tolerance its ask recorded and the pane answered True").
  * `test_preview_moment.py::test_the_engine_uses_the_panes_tolerance_not_its_own_stale_copy` fails on the old tree as
    `TypeError: FrameArrived.__init__() got an unexpected keyword argument 'half_frame'` - the field it pins did not
    exist; the behavioural red for the same fact is the cadence row above.
  * `test_preview_baselines.py::test_the_ask_has_exactly_the_write_sites_the_table_lists` -> the old tree writes
    `_display_seek_pending` at six sites, the after-table names two.
INTERFACE:
- `src/preview/use_cases/seek.py::set_display_ask(tab, *, pending: bool, generation=<unset>, fraction: float|None = None, why: str = "", holder=None) -> bool`
  - THE one writer of the pane's open ask (`_display_seek_pending` + `_seek_generation`): announces `LoanAsked` on the
  open and `LoanClosed` on a close that closes something; returns whether the state changed. `holder` is the object the
  field lives on when it is not the page (the unbound `DisplayBridge`); the announcement always goes to the page.
- `src/preview/engine.py::LoanClosed(source: Source = Source.FEED)` - new event: drops `loan_pending/loan_source/
  loan_seek/loan_target` when the page closes the ask it wrote; idempotent, no effect, a no-op for another source.
- `src/preview/engine.py::FrameArrived.half_frame: float|None = None` - the pane's tolerance at this picture; `None`
  keeps `EngineState.half_frame` (the pre-W4b behaviour for a hand-built caller).
- `src/preview/engine.py::FrameShown(moment: float)` - the pane ACCEPTED a picture at `moment`: corrects the engine's
  baseline to the picture on screen after a page refusal the engine does not model.
- `src/preview/decision.py::older_than(moment, pane_moment, half_frame) -> bool` - the one spelling of "the pane has
  passed this picture"; used by `may_paint`, `engine._not_passed`, `engine._at_or_after_the_ask`.
- `src/ui/tabs/ProcessTab.py::_shadow_loan_closed(why: str = "")` and `_shadow_frame_shown(moment: float)` - the page's
  two announcement seams (the "is there an engine" guard lives here); `_shadow_loan_closed` is in `port.REPORTS`.
- `src/ui/tabs/ProcessTab.py::_note_shown_moment(page, pane, offered, source=None)` - the page's one picture-moment
  write: reads `pane.shown_moment()`, moves `_preview_playhead` (not for a QUEUE picture) and announces `FrameShown`.
- DELETED: `VideoPreviewSurface._result_moment` (the pane's second copy of `_shown_time`), `EngineState.half_frame` as
  the moment rule's input (it now only serves as the fallback), and the five direct `_display_seek_pending` writes.
KNOWLEDGE:
- `REPORT.md` §"Previewer wave W4b" with the anchor `<!-- wave-w4b-baselines -->`: the measured baselines table (field,
  role, mention count, every write site, every reader module, the question it answers) and the ask's write-site history.
  `tests/preview/test_preview_baselines.py` is the executable half: it re-measures the counts, verifies every cited
  write site and refuses a write outside the table or a new `self._*moment*`/`_*playhead*` field in either `__init__`.
- The durable finding for the next wave: the tree measured FIVE moment baselines on `0ed74f1a`, not the plan's three
  (`_shown_time` is the pane's own second copy; `_queue_pane_position` is a different file's timeline), and the ask had
  SIX transitions, not three (`start_loan` and `clear_pending` were the two silent closes the plan did not count).
SELF-REVIEW:
- Re-read `set_display_ask` against every former write site; `grep -rn "_display_seek_pending" src` now shows two
  assignments (the writer + the bridge's constructor default).
- Re-read `older_than` against the deleted `may_paint` condition and `_not_passed`: same comparison, same `>=`
  boundary, same "no moment on either side is not a pass".
- Re-read `_note_shown_moment`'s call sites: sink commit, `set_result`, `set_frame` (the legacy double) and the planes
  funnel - the display route's own write at old line 797 is gone.
- Ran the brief's two acceptance commands on the merged tree; ran the red-before above against the base src and
  restored with `git checkout HEAD -- .` (tree clean, 16/16 new tests green after the restore).
- Kept `test_preview_ui_image` untouched; it passes in its scope (`2 passed`).
SUMMARY:
- The open ask is an event-carried fact with ONE writer: `set_display_ask` (open announces `LoanAsked`, close
  announces `LoanClosed`), called by `request_display_seek`, `DisplayBridge.present`, `start_loan`, `clear_pending` and
  `on_preview_pause_toggled`. The field has two assignment sites in the tree.
- The moment has ONE owner: `VideoPreviewSurface._shown_time` (what `shown_moment()` answers). `_result_moment` is
  deleted; the engine's `EngineState.moment` follows the picture (`FrameArrived` + `FrameShown`) and its rule and
  tolerance are `decision.older_than` + `FrameArrived.half_frame` (the pane's at that picture); the page's playhead's
  picture half is read back from the pane.
- `_preview_playhead` (11 writes, 42 mentions) and `_queue_pane_position` (4 writes, 16 mentions) stay as POSITIONS and
  are named as such in the table; their remaining writers are intent writes (job start/stop, a parked moment, a held
  ask, the queue's own file).
- Five commits: measurement table + gate, the ask's one writer, the moment collapse, the cadence red, the docs/gates.
DEVIATIONS:
1. The tree measured FIVE moment baselines where the plan said three (supervisor's own counts agreed on
   `_display_seek_pending` 15 lines / `_result_moment` 10 / `_preview_playhead` 40 / `_queue_pane_playhead` 4). I
   reported five (adding `_shown_time`, the pane's second copy, and `_queue_pane_position`, a different file's
   timeline) and the wave leaves four: one owner, two derived, one position.
2. Supervisor counted "four write sites" for `_display_seek_pending` including `ProcessTab.py:1090`. I measured SIX
   transitions (`display_bridge.py` 82/395/451/469, `seek.py:415`, `transport.py:95`) with `ProcessTab.py:1090` being
   the read-through proxy (a `_bridge_field` binding, no value written) - the table's site test excludes declarations
   and proxies explicitly, and both are named in the prose.
3. `tests/conftest.py` gained three `TYPE_MARKERS` rows and `tests/contracts/test_preview_boundary.py` gained two
   page-double rows + the getattr ratchet 167/85 -> 169/86; `src/preview/port.py` gained one allowlist read
   (`_display_seek_pending` in `use_cases.seek`) and one `REPORTS` entry (`_shadow_loan_closed`). Each is a gate the
   wave's own change needed, named rather than absorbed.
4. Full-suite arithmetic: +16 collected, 3309 passed (+15) and 66 skipped (+1) against `0ed74f1a`'s 3294/65. The extra
   skip is not one of the new tests (all 16 pass together and in the full run); the baseline's 65 is below the 66 the
   W4a record also carried, so the difference is environment-dependent (`importorskip` in a file outside the new set),
   not a regression. Named, not "fixed".
5. In-scope file not touched: `src/preview/file_bridge.py` still writes `_preview_playhead` from the frame it commits
   (line 193). It is a different route's picture publication, outside this brief's §5 list; the table names it as one of
   the page's position writes rather than pretending it derives from `_note_shown_moment`.
6. `_admit_picture` keeps reading `shadow.state.loan_pending` as a fallback: a start's `JobStarted` loan is legitimate
   while the page's own flag is still False (the renewal writes it). The close now reaches both copies, so the
   fallback can no longer resurrect a CLOSED ask - pinned by `test_a_closed_ask_does_not_refuse_the_next_streaming_frame`.
