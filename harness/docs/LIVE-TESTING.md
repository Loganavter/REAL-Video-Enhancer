# Live testing without the owner (the RVE control surface)

The offscreen platform cannot answer the questions that matter for painting work: it has **no QRhi**, and `QWidget::grab()`
**re-renders** the tree, so a stale frame or a compositing bug simply disappears in the screenshot. Until this existed, the
owner had to sit at the machine and be the instrument.

`src/devtools/live/live.sh` boots the real app on a **private** X display, drives it through its own always-on control
channel and takes real framebuffer screenshots. It is the RVE analogue of BlinkTable's MCP surface: one command per action,
no human in the loop.

```bash
src/devtools/live/live.sh up            # lease a free display (:90+), start Xvfb if needed, boot the app, wait for ready
src/devtools/live/live.sh shot          # root-window screenshot -> prints the PNG path (the real framebuffer)
src/devtools/live/live.sh ask "where:"  # one control-channel request; JSON answer on stdout
src/devtools/live/live.sh click 420 300 # a real click through X (hit-testing included)
src/devtools/live/live.sh move 420 300
src/devtools/live/live.sh key Return
src/devtools/live/live.sh down          # stop the app and the Xvfb it started (by PID)
```

## Control-channel verbs (`ask "…"`)

`where:` (which build/toolkit is loaded), `state:` (render/queue state), `focus:` (the widget that HAS the keyboard, with
its ancestry — the instrument for a keyboard walk: a focused control paints like a hovered one, so neither a screenshot
nor `state:<name>` can answer "where did the arrow key go"; the answer carries `window_active` separately, and on a
long-lived instance without a window manager that is often False while the app's own focus is real),
`probe:` (static control inventory),
`probe_at:X,Y` (what is under a point, rendered colour + widget chain), `grab:[path]` or `grab:<path>@<objectName>`
(one widget's own picture — for the preview pane that is `grabFrame()`, the pane's framebuffer, so a zoom or a pan can be
measured without cropping the window), `repaint:` (force a full repaint, the way a window resize would), `click:X,Y`,
`hover:<objectName>@x,y` (the widget's own hover picker at that point — the only way to see a hover rule on this host,
see trap 8), `drag:<objectName>@x1,y1:x2,y2` (a real press/move/release through Qt), `dragwidget:<objectName>@x1,y1:x2,y2[#shot:<png>]`
(the same gesture addressed to the WIDGET, for a drag that lives in a widget-local filter — the queue's row drag; the
shot photographs the root with the button still down, where the ghost and the landing line exist),

### The queue's own clock: `RVE_QUEUE_TRACE=1`

"The list lags when I flick it" is a question about the phases of one pass, and a profiler is a heavier instrument than
the answer needs. Started with `RVE_QUEUE_TRACE=1`, the queue accumulates one BURST (a scroll event, a jump, a landed
thumbnail all extend it) and writes ONE line per interaction to `log.txt` (or `RVE_LOG_FILE`) when the queue goes quiet
for 350 ms — `info` level, so `RVE_LOG_DEBUG` is not needed:

```
[queue-trace] burst wall=714.5ms bound=38 released=20 scrolls=1 restates=18 decodes=3 landed=3 arrivals=3
              refresh=6/77.6ms restate=18/11.5ms thumbnails=5/0.2ms arrivals=3/12.3ms paints=42/51.0ms
              layouts=6/0.7ms set_jobs=1/54.8ms
```

`refresh` CONTAINS `restate` and `layouts` (a rebind restates the row inside the window pass); `paints`, `thumbnails`
and `arrivals` are independent. `bound`/`released` are the rows the pass took and let go — the denominator a
millisecond figure needs. `decodes` counts starts, `landed`/`dropped` are counted where the answer arrives on the GUI
thread (`dropped` = a decode whose row left the window before it started: free). Measured 2026-12-10 on a 300-row
500-px table: the flag costs nothing measurable — a 20-jump flick ran 2630.9 ms with it off and 2641.4 ms with it on,
worst event-loop gap 56.2 ms in both.

Read a flick of that table as: `refresh` ~700 ms (of which `restate` ~240 ms), `paints` ~340 ms, `thumbnails` ~160 ms.
That split is what says which lever is left — the painted path addresses `paints`, the one-region-pass rebind addressed
`restate`. `wheel:<objectName>@x,y[:delta]`
(one or more notches, default 120; the answer's `accepted` says whether the widget consumed it), `hold:`/`release:` (a
button kept down, for the LMB compare), `queue:…`, `select:…`, `move:…`, `job:…`, `audit:…`, and `rhi:[hold_ms]` — the
QRhi probe described below.

Answers are JSON files written under the control directory (`/tmp/opencode/.rve-control` by default), so two clients never
eat each other's reply.

9. **Boot from an INSTALLED root, not from the checkout.** The app resolves its data root as `APP_DIR/backend` else
   `os.getcwd()/backend` else `~/.local/share/REAL-Video-Enhancer` (`src/constants.py`). Booted with the checkout as
   cwd it finds no backend, `anyBackendsInstalled` is False, and a first run opens
   *"Welcome to REAL Video Enhancer! Please install at least one backend to get started."* as a MODAL — the main window
   never appears, and every key or click is eaten by that dialog (measured 2026-12-04: a whole keyboard walk reported
   `Button < ConfirmPopup < MainWindow` for thirty steps). `cd` into an installed root (one that has `backend/rve-backend.py`
   and `python/python/bin/python3`) before `live.sh up`; `PYTHONPATH` still puts the checkout's code first, so the code
   under test is the checkout and only the data root is the install.

10. **X input focus is nobody's job on a bare Xvfb.** There is no window manager, so a click does not give the window
   keyboard focus and `xdotool key` delivers to the root: the app sees nothing. Set it explicitly —
   `xdotool windowfocus "$(xdotool search --onlyvisible --name '.+' | tail -1)"` — after boot and after every
   programmatic page switch.

## The `rhi:` probe — is a `QRhiWidget` safe in this window?

The preview surface will be the first `QRhiWidget` in RVE's window. `ask "rhi:2500"` creates a plain one inside the
running window, renders a few frames, keeps it on screen for the hold (so `import -window root` can photograph it), writes
a `grabFramebuffer()` readback plus a whole-window tree grab, and answers:

```
{initialized, frames, api, visible, grab_saved, grab_path, grab_size, window_saved, window_path, failures}
```

Measured 2026-11-23 on Xvfb + llvmpipe (this host, `xcb`): `initialized: true`, `frames: 2`, `api: Api.OpenGL`,
readback 320×180 solid `#2f6f4f`. So RHI initialises and presents inside this window on this path; the owner's GPU/Wayland
run is still the final word for the shipped platform.

## Traps this harness encodes (each one cost a session)

1. **Never the owner's display** (`:0`, `:1` or their Wayland socket). `live.sh` leases from `:90` up and skips a display
   that is already in use.
2. **Kill by PID**, from the pid files. `pkill -f live_boot.py` matches the shell running the command and SIGTERMs it —
   observed, mid-experiment, twice in one session.
3. **`xcb` needs software GL here**: `LIBGL_ALWAYS_SOFTWARE=1` (llvmpipe) is what makes QRhi/OpenGL initialise when the
   host has no GPU-backed GL for Xvfb.
4. **Empty the GTK appmenu module and the platform theme** under xcb: the module aborts the process at boot on this host
   (`Settings schema 'org.appmenu.gtk-module' does not contain a key named 'backends-allowed'`).
5. **`grab:` is not screen truth.** It re-renders; `import -window root` (what `shot` does) is the framebuffer. Use the
   first for "what should be there", the second for "what is actually there".
8. **The leased display delivers NO pointer motion.** Measured 2026-12-02 on a fresh `instance_boot`: `xdotool
   mousemove` over the queue row's "..." region and over each of the five ribbon cells moved not one pixel (the
   captures are byte-identical to a baseline with the pointer parked in the empty pane), while an `xdotool click 1` on
   an inner tab DID switch it and a `click:<widget>` verb still works. So button events arrive and motion does not, and
   "hover paints nothing" is indistinguishable from "no hover ever happened" through the pointer. Use `hover:<widget>@x,y`
   instead: it calls the toolkit's own `_update_hover_region`, the entry `mouseMoveEvent`/`enterEvent` funnel into, and
   answers the region it lit — so the point's landing is proved before the pixels are read. Positive control: hover a
   region that MUST plate (the queue row's "...", the folder glyph) in the same run; if that capture is also identical,
   the instrument is broken, not the app.

7. **A synthetic click can miss a small region, and an overlay can hide from the capture.** Measured 2026-12-02: the
   queue row's "..." is a ~13 px region at the row's right edge, and `click:<widget>@x,y` hit-tests the point, so a
   point a few pixels off lands on the status region and only selects the row - the owner's own click opened the menu
   while the channel reported nothing. Two rules follow: aim a region click at the region's own rect (read it with
   `probe_at`, do not guess the offset from the glyph), and when a capture shows nothing, say "the channel did not see
   it", never "it does not work" - the instrument has a blind spot list of its own, this is one of them.
6. The app's control directory is the server's choice, not the repo's: read it from the boot log (`control channel: ready
   in …`) or set `RVE_CONTROL_DIR`. **The channel is opt-in** (2026-11-24): unset or empty installs nothing,
   `RVE_UI_CAPTURE_SERVER=1` gives the diagnosis channel on the default box with **no page walk**, and a directory is a
   capture run that warms every page once (`capture-server: ready (13 pages)`) and restores the page it started on.
   `live.sh`/`ui_live.py` always pass a directory, so the harness is unaffected.

## One drag step, measured inside the process

`harness/scripts/live_drag_probe.py` answers "what does ONE drag step cost" — the gesture, not a handler. It exists
because trap 8 below is absolute: a leased display delivers no pointer motion, so `xdotool mousemove` and
`drag_from_to` cannot reproduce a selection drag at all. QTest drives the QPA layer inside the process, and the event
takes the same parent-chain walk a real pointer does, so the probe can count deliveries and time the step.

```
PROBE_MODE=field PROBE_STEPS=20 PROBE_OUT=/tmp/opencode/probe.json \
    "<runtime>/venv/bin/python" harness/scripts/live_drag_probe.py
```

`PROBE_MODE` is `widget` (deepest visible widget), `field` (the settings page's painted line field, pinned by object
name so an A/B compares the SAME widget) or `idle` (no mouse at all). `PROBE_COORDINATOR=off` stubs the app-wide hover
filter, `PROBE_PROFILE=1` adds cProfile's top frames by tottime. The JSON carries per-step deliveries, hover passes,
milliseconds (median/p90/max) and — in field mode — the text the drag selected, so a "fix" that stops selecting is
visible in the same record.

Two numbers it produced on 2026-12-09 make the shape of a stall readable: **deliveries per step** (how many times Qt
handed one physical move out; it equals the widget's path depth when nothing accepts it) and **passes per step** (how
many times a per-event sweep ran). The same field went from 21 and 22 with ~26 ms median to 1 and 2 with ~7.7 ms; an
`idle` run is the control — it shows the app's own background bursts, so a slow step is not automatically the drag.

## The preview pane has its own measurement file

`src/preview/transport/telemetry.py` writes the pane's numbers to `preview-log.txt` in the app's working directory (override with
`RVE_PREVIEW_LOG_FILE`), never into `log.txt`. One record per line, appended and flushed, with a header per process:

```
# preview telemetry session 2026-11-24T20:45:41 level=1 pid=3103220
preview: session file=/…/preview-log.txt pane_w=504 pane_h=721 dpr=1.0 mode=single
preview: stats frames=24 paints=27 up=24 up_ms=0.01/0.02/1.34 pass_ms=0.40/0.52/0.98 gui_ms=0.62/0.71/0.98 int_ms=41.2/44.0/90.1 shown=f209 pair_off=0/27 pair_lone=0 pair_sub=2 pair_ahead=1 pair_behind=1 seek_ms=38.4/… mb=1.2 window_s=1.0
preview: compare fill asks=0 arrivals=2 held=27 held_decoder=27 playhead=3.560 held_newest=3.583 target=- span=-
preview: draw mode=sbs half=pair result_t=3.560 result_idx=208 result_moment=3.560 generation=3 … original_t=3.560 … record=delta
preview: seek press fraction=0.4210 produced=0.3800 target_s=3.542 target_frame=208
preview: seek decide press=7 route=display target_s=3.542 target_frame=208 produced=0.3800 edge_s=7.845 answerable=1 generation=3
preview: seek turnaround_ms=38.9 target_frame=208 press=7 landed_time=3.560 delta_s=+0.018 landed_seq=208 target_gen=3 landed_gen=3
preview: frame seq=208 t=3.560 gen=3 gui_ms=-
preview: hold on playhead=12.500
```

`preview: draw` is a **DELTA record** at the default levels: the pane writes one only when the accepted picture or the
geometry changes, so a quiet pane writes none and its absence means "no change", NOT "no paint". At level 2 it is one
line per paint. The line says which it is: `record=delta` below level 2, `record=paint` at level 2. **Count paints with
`stats paints=`, never by counting `draw` lines** - a cleared pane repaints through the empty-pane draw and writes no
`draw` line, so `0 draw lines` is its healthy state. A row that depends on the ABSENCE of a draw line must say so in its
own text (the live matrix's rows do).

`pair_off` is paints whose halves were more than a frame and a half apart **in the pane's own cadence** (the counter used a hard-coded 24 fps until 2026-11-27, which read a two-frame gap at 60 fps as 0); `pair_lone` counts paints that showed ONE half and are in `pair_off`'s denominator, so a pane painting alone reads as such instead of as a perfect pair.

**A press is one record with a lifecycle** (`src/preview/transport/press.py`), and that is the unit to read. Before it, the log
could say where a seek was asked to go and - on the happy path - where it landed, while four of the owner's own
sessions pressed four times each and produced no line about the result at all. Now:

| line | meaning |
|---|---|
| `seek press` | the raw press (fraction on the strip, produced share at that instant) |
| `seek decide press=N route=…` | where it went (`display`, `tail`, `decoder`, `queue`) and whether that route can answer it. `answerable=0` always carries `why=` - `target-past-produced-edge` means the renderer has not written that frame yet, so the press is a request for the future, not a bug |
| `seek stream press=N seq=… t=… not_the_answer=1` | a streaming picture arrived while the press was open and was **not** painted as its answer (once per press) |
| `seek turnaround_ms=… press=N …` | the picture that settled it, with its own media time and both generations (`closed`) |
| `seek refused press=N reason=…` | the route cannot answer (no process, nothing written yet, a decoder error) |
| `seek superseded press=N by=M` | a newer press replaced it before an answer - normal for a drag, and now visible instead of silent |
| `seek abandoned press=N reason=…` | it was open and nothing arrived (a backend that died, a route that went away) |

Exactly one `decide` and exactly one outcome per press, so a press with no outcome line is a defect by definition.
`frame … t= gen=` names the picture that was painted - with or without a seek - because "which frame did we draw" has
to be answerable from the log alone.

Collection:

```bash
RVE_PREVIEW_LOG=1 python REAL-Video-Enhancer.py     # events + one aggregate line per second
RVE_PREVIEW_LOG=2 python REAL-Video-Enhancer.py     # + one line per frame (short sessions only)
RVE_PREVIEW_LOG=0 …                                  # events only (the default; the flag may also be unset)
```

What the fields mean, so a line can be read without the source:

* `frames` - pictures the pane ACCEPTED (`set_frame`, plus `set_original` for a compare mode's source half). Counted in
  one place only; a `frames=2` line is two pictures, not one picture twice.
* `paints` - completed render passes, including the empty pane's clear. A cadence with `frames=0` means "the pane was
  repainted and nothing fed it". This is a **per-window** counter: it is reset at every `stats` line, so the paints a
  window received are the SUM of that window's `paints=` values (the live matrix's `window_paints`). It is the only
  honest answer to "did anything repaint" - a count of `draw` lines is not.
* `draw` - a DELTA record at levels 0/1 (one line per picture or geometry change; none for a cleared pane's repaint)
  and one line per paint at level 2. `record=delta`/`record=paint` says which. `rect=` (the drawn picture's box) is
  written by the compare-mode (`half=pair`) draws only; single-mode draws carry no `rect`, and the matrix reads a
  rect from the CURRENT session only, never from an earlier run in the same file.
* `up` / `up_ms` - uploads and the cost of the **enqueue call** (`QRhiResourceUpdateBatch.uploadTexture`), which is
  microseconds: the copy itself happens inside the pass, so `up_ms` is not the hand-off cost - `pass_ms` is. `up` counts
  every upload, including a re-upload on resize and the compare mode's second picture, so `up > frames` is normal.
  `up=0` with `frames>0` means the pane received pictures and no paint followed that second - a finding, not a bug.
* `pass_ms` - one render pass end to end (resource update + draws + `endPass`). This is the pane's real cost per
  painted frame; an empty pane's clear is measured too, which is how "the pane repaints 10x/s while idle" shows up.
* `gui_ms` - the GUI thread's per-frame path in the app (`bytes` -> `QImage` -> `.copy()` -> RGBA conversion), measured
  at the call site and handed to the pane. A dash is meaningful: the live feed builds its picture on the display
  thread, so the GUI thread had nothing to time.
* `int_ms` - interval between paints: median/p95/max. On an idle pane it measures repaint-on-demand, not video cadence.
* `seek_ms` - press -> the picture that ANSWERS the request. A turnaround under `MIN_SEEK_MS` (1 ms) is logged as
  `seek instant`, and on the shipped reader that can no longer happen: it means the producer could not name a
  generation and the old "any named picture" rule closed the seek on whatever was already in flight.
* The times and generations above come from the display-channel path (a running render). A press on a finished file or
  on a preview's own tail closes through the decoder instead and logs `landed_frame` without `landed_time`; its delta
  is in `log.txt` as `seek: press wanted X, the picture landed at Y`.
* `produced` - the share of the timeline the renderer had already written when the press landed. A press past it is a
  request for a frame that does not exist yet, which is a different event from a press inside the produced band.
* `target_frame` / `target_s` - the frame and the second the press pointed at (`fraction x total`; the total is the
  render's frame count, `duration x fps`, or the clip's own count).
* `landed_time` / `delta_s` - the media time the published picture carries, and its distance from `target_s`. **This is
  the number that answers "did the seek go where it was told"**: the display channel's header carries a media time for
  EVERY picture (`<IHHBBBI d`, the trailing double) - the seek path stamps the frame it decoded, and the streaming path
  derives one from the export's counter - so a time alone does NOT prove the picture is the one the press asked for. A
  picture the writer cannot name at all carries `TIME_UNSET` (-1) instead of pretending to be second zero.
* `target_gen` / `landed_gen` - the seek generation the press wrote, and the generation the picture says it ANSWERS
  (`flags` bit 0 plus the reserved word in the same header). A held seek closes ONLY on `landed_gen >= target_gen`, and
  a streaming frame answers no generation at all. This pair is what makes the times above decidable: on 2026-11-24 a
  press at 1.888 s was closed by the streaming frame at 4.046 s (`delta_s=+2.158`) because that frame carried a time
  too, while the answer arrived one publication later with nobody waiting for it.
* `landed_frame` / `landed_seq` - the picture the PANE was painting when the seek closed: a decoder's frame number, or
  the display channel's sequence. **Neither is the renderer's frame counter** - that counter named a frame the pane was
  not showing once, and a `landed == target` from it proved nothing.
* `shown` - `f<n>` (a decoder's frame) or `seq<n>` (the display channel's sequence). A dash means no picture yet.

### The compare's supply line (`compare fill`)

One line per second of the compare's source supply, written by `ProcessTab._compare_fill_report`:

* `asks` / `arrivals` - counts **since the previous line** (the window is the line's own second; the line carries no
  `window_s`, so do not compare `asks` across lines of different cadence).
* `held` - every picture in the source **register**: both producers, capacity 32, no time window. This is the field
  renamed from `pool=`, which before `6c8f54b8` meant only decoded frames pruned to a +-0.5 s window - a note written
  before that commit and a line written after it quote different quantities, which is why the name changed rather than
  the number.
* `held_decoder` - how many of `held` the comparison decoder offered. The `held_block` split retired in phase 4b2
  (2026-12-03) with the renderer's second segment: the pair's publication carries the original half, so the register has
  one producer and a block field would always read 0. A line written before that commit may still print `held_block=`.
* `held_newest` - the newest moment held **for the result's current generation**; the field was `newest=` and the filter
  was invisible, so `held=24 held_newest=-` read as an empty pool. It is not: 24 pictures are held, none of them from
  this generation. A dash is that answer, not a measurement failure.
* `playhead` - the picture the pane has ACCEPTED (not the seek's requested position).
* `target` / `span` - the LAST ask of the window (they are not cleared when the line is written), so `asks=0 target=3.542`
  prints a request that may be stale.

### Reading a record back

Fields are `key=value` tokens separated by spaces. A value that carries a space, a quote or a backslash is
double-quoted and escaped, and a newline is written as the two characters `\n`, so one record is always one line:

```
preview: seek refused press=1 reason="queue-decode-failed: boom happened = exit 1"
```

`telemetry.parse(line)` is the reader that survives that (`{"_event": "seek refused", "press": "1", "reason":
"queue-decode-failed: boom happened = exit 1"}`); `_event` is the record's kind. Splitting the line on spaces and calling
`dict(part.split("=", 1))` - what the old `awk`-style readers did - truncates that reason to
`queue-decode-failed:`.

### The backend's own `since process start` lines

There are **two** zeros behind that one label today, and a reader must know which a number used:

* `phase: backend init … s since process start` is measured from `backend/src/utils/util.py`'s `PROCESS_START`, set when
  the entry point imports `Util` (its first backend import) - the closest mark to "the process exists" that a phase line
  can use.
* `startup: first frame enqueued … s after process start` and `render loop: … total … s since process start` are
  measured from the SAME zero since 2026-11-27: `RenderVideo` used to keep its own `_T0`, set at that module's import
  after torch/tensorrt, so the two labels named seconds from different origins and `startup:` could read SMALLER than
  `phase: backend init`. That clock is gone; every "since process start" line says `(Util import)` and is measured from
  `utils/util.py`'s mark.

All three numbers can be subtracted now, because they share one zero. Do not carry a number across dates without
checking which label it carries: a pre-2026-11-27 `startup:`/`render loop:` line is a RenderVideo-import measurement,
not a process-start one.

## The same surface as an MCP server (`src/devtools/live/mcp-server/app`)

`live.sh` is the shell handle; the MCP server is the typed one, and it is what an agent should call.

```
python3 src/devtools/live/mcp-server/app/server.py --check   # catalog + protocol revision
python3 src/devtools/live/mcp-server/app/server.py           # serve MCP over stdio (no third-party deps)
```

17 tools: `instance_boot|stop|status`, `window_screenshot` (root framebuffer, screen truth), `window_grab` (re-render),
`where`, `state`, `control_inventory`, `widget_at`, `rhi_probe`, `click_at`, `drag_from_to`, `key_press`, `type_text`,
`repaint`, `control_read`, `control_write`. Reads never share a tool with writes; `control_*` accept only the app's own
read/write verb sets. The transport is BlinkTable's hardened one (MCP `2026-07-28` plus the legacy handshake).

Wiring (opencode config — the key is `mcp`, not BlinkTable's doc's `mcpServers`; verified against the SDK's
`McpLocalConfig`):

```jsonc
"mcp": {
  "rve": {
    "type": "local",
    "command": ["python3", "<repo>/src/devtools/live/mcp-server/app/server.py"],
    "cwd": "<repo>",
    "environment": {"RVE_REPO_ROOT": "<repo>"},
    "enabled": true
  }
}
```

Measured against the real client: opencode sends `params._meta` with trace fields and **no** `protocolVersion` on every
call. Treating any `_meta` as the modern stateless envelope rejected every tool with "missing the required envelope
key(s)" while `tools/list` worked — a connected-looking server whose every call failed. The transport now detects the
envelope by `protocolVersion`, and `test_mcp_server.py` pins that case. A running server does not reload the TOOLS: after an
edit to a tool's schema or description, the session must be reopened. The app's verb SETS are no longer cached that
way - `catalog.py` re-reads them from `src/ui/capture/capture_server.py` by mtime on the first call after a change, so a verb
added to the channel is drivable immediately (`wheel:` was added exactly because a missing one pushed a live check into
hand-driven `xdotool`; `tests/test_control_wheel_verb.py` fails if the channel grows a verb the catalog cannot drive).

### Capturing the 13 pages (A/A and regression tables)

`src/devtools/live/live.sh ask "all" 600` walks every page stem (`nav0..nav4`, the tab variants) and writes a
`<stamp>/` directory under the control dir with a `.png` and a `.json` per page. The whole walk takes about four
minutes on this host — a client timeout below that gives up while the server is still working, and the files are the
answer. `capture:` prefixed names are **not** a valid spec (the dispatcher passes the raw text through), the bare word
`all` is.

Compare two captures with the toolkit's model - the tool lives with the widgets it compares:
`PYTHONPATH=<toolkit>/src python3 -m sli_ui_toolkit.devtools.ui_diff compare --stock-dumps A --new-dumps B
--stock-png A --new-png B --baseline harness/ui-diff-baseline.json` (the page tolerances are this app's
data - a flat `page -> tolerance` table recorded 2026-11-24: nav0 0.5 for the bundled Fira Mono heading, the
Process rows 6.0 for the per-boot re-probe, the rest 0.05. It only shrinks: `--record-baseline` lowers a page
that got cheaper and refuses one that grew
data and sit in that JSON; the tool itself is `sli_ui_toolkit.devtools`). Two captures of the same tree are the instrument's A/A: 2026-11-23 it read 0.00 % on all 13 pages,
142/142 widgets inside budget, 409/409 nodes identical — that is the floor the 0.05 % page budget is measured against.

### Preview renders and the LMB compare

`src/devtools/live/live.sh ask "preview:/path/clip.mkv" 420` loads the clip, switches to the processing page and presses
**Render Preview** — the one path that sets `RenderOptions.isPreview`, writes the streamable preview file and feeds the
pane (the plain `render:` verb leaves the pane empty). The answer names the preview file, its size, and what the pane
holds: `class`, `visible`, `has_frame`, `frame` and `progress` (rendered, total, playhead, duration).

Four answers this verb learned to give the hard way (2026-11-23, 2026-11-25):

- **`finished` is the backend child's exit, never the button's look.** The transport button is enabled in *every*
  render state (`ProcessTab.RENDER_CONTROLS`; one button carries play/pause/resume), so "enabled" was always true and
  the verb answered `finished: true` in ~1.2 s while the render ran 18-20 s and wrote 493 frames (measured three
  times on 2026-11-25: 18:19, 18:43, 18:45). The rule (`src/ui/capture/capture_server.py: PreviewWatch`) requires a child the
  press did not inherit, its EXIT, and either a non-empty `_preview.mkv` or the app's own completion path (`idle`
  after the job). A child that is alive keeps the verb pending however the button looks; an exited child that wrote
  nothing is an error, not a finish.

- **A refusal is named, with the app's own words.** A click that leaves no backend and an enabled button is a refusal,
  not a render that finished in 0.9 s: `error` carries the toast text (`Video is not loaded!`, `Not a valid input!`,
  `End time must be greater than start time!`). Nothing about a refusal reaches the app log.
- **The backend child lives on the ProcessTab** (`processTab.renderProcess`); `window.renderProcess` does not exist,
  and reading it made every real render look refused.
- **The answer is bound to its own request id**, because the verb answers from timers seconds later: without that, a
  `state:` probe sent meanwhile claims the preview's answer and the caller sees `widget not found`.

`state:<objectName>` on a pane also reports `progress` and `strip` (`[x, y, w, h]` of the seek strip), which is what a
live seek is measured with: press the strip with `drag:previewLabel@x1,y1:x2,y2` and watch `playhead` fall behind
`rendered` instead of being dragged back to the edge. On a checkable widget `state:` also reports `checked`, which is how
the preview's transport toggle is read.

The preview **stands paused**: `preview:` starts it holding the first frame it decodes, and it does not advance until
`click:previewPauseButton@20,20` is sent (checked = paused; the glyph is the action a press performs - a play symbol
while paused). A second press holds it again, and a finished render hands over to the file decoder *paused on the frame
the pane already shows* rather than auto-playing. Measured 2026-11-23: at 52/300 produced frames the playhead stood at
0.12 s, after the press it advanced 0.64 -> 2.84 s while `rendered` went 166 -> 230, and after the second press it held
3.48 s through the end of the render.

A `click:` on a widget that is not a painted list used to raise (`_rows` on a toolkit `Button` is a list of content
rows, not the rows widget) and that exception **killed the poll loop** - every later request timed out. The loop now
answers the error and keeps polling; the geometry chain guards both attributes.

With a frame in the pane, the LMB compare is testable: hold the button with `xdotool mousedown 1` (a click is too fast
to capture), take a root screenshot while it is held, then `mouseup 1`. 2026-11-23, on a letterboxed 160x120 clip with
auto border cropping on: the render cropped to 160x64 (pane frame 320x128), and the held-LMB frame was the **source
decoded with the same crop** — no bar rows in either picture, 26.5 % of the pane's pixels differ by more than 8 levels
(source vs the upscale), framing identical.
