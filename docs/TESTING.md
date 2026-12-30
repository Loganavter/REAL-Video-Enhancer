# Running and classifying the test suite

The suite lives in `tests`, GROUPED by its type: most files are in `tests/<type>/test_*.py`, with `conftest.py`,
`fixtures/` and `tools/` at `tests/`. The directory is a convention, not the classifier: `pytest.ini` points
`testpaths` at `tests`, every group directory is on `sys.path`, so a test may still import a sibling module by its
bare name, and `TYPE_MARKERS` is keyed by file BASENAME. A file stays typed by its entry even when its directory
differs: currently 17 files live outside `tests/<their type>/` - `tests/integrations/` (3, typed `contracts`),
`tests/runtime/` (5, typed `contracts`), `tests/packaging/` (4, typed `gate`), `tests/preview/replay/` (3, typed
`preview`), `tests/control/test_preview_dump_parity.py` (typed `preview`) and
`tests/render/test_preflight_queue.py` (typed `queue`). Two axes are assigned from the file basename by
`tests/conftest.py::pytest_collection_modifyitems`:

- **type** — one subject per file, from `TYPE_MARKERS`; opt in with `-m <type>`;
- **slow** — the orthogonal wall-time shelf, from `SLOW_FILES`; opt out with `-m "not slow"`.

Both are set by the file BASENAME (not by its directory and not by decorators sprinkled through test bodies), so a
file cannot drift from its tier without the classification table saying so; moving a file between group directories
does not change its type, and a file in no directory at all is still classified.

## The gates

Fast gate (everyday; deselects the eight measured slow files):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest tests -q -o addopts="" -p no:cacheprovider -m "not slow"
```

Full gate (the one that counts; runs everything once):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest tests -q -o addopts="" -p no:cacheprovider
```

Shorthand forms used in conversation: `pytest tests -m "not slow" -q` (fast) and `pytest tests -q`
(full). The `-o addopts="" -p no:cacheprovider` flags are the cell form: this interpreter has no plugin that consumes
`addopts`, and the cache provider is disabled to keep a cell's tree clean.

## Type taxonomy

Each row is one registered marker, the subject it owns, the command that selects it, and the live file count in
`TYPE_MARKERS` (the gate test below checks every row's count against `TYPE_MARKERS`, which is itself pinned 1:1 to
the files on disk).

| type | what it owns | command | files |
| --- | --- | --- | --- |
| preview | preview pane, transport, compare, pair and session state | `pytest tests -m preview -q` | 80 |
| queue | render queue model, rows, menu, properties dialog and run cards | `pytest tests -m queue -q` | 34 |
| render | render command, job lifecycle, output naming and failure reporting | `pytest tests -m render -q` | 29 |
| control | capture-server control verbs and channel wiring | `pytest tests -m control -q` | 16 |
| video | frame transport, decoder, tail, shared memory and pixel formats | `pytest tests -m video -q` | 25 |
| seek | seek routes, press tickets, profiles and frame readers | `pytest tests -m seek -q` | 6 |
| nav | keyboard focus walk, navigation rail and page order | `pytest tests -m nav -q` | 10 |
| app | app-wide startup, shutdown and model rescan wiring | `pytest tests -m app -q` | 6 |
| settings | settings store, settings pages, language and scale rows | `pytest tests -m settings -q` | 35 |
| ui | toolkit widgets, dialogs, themes, typography and icons | `pytest tests -m ui -q` | 21 |
| window | window shell geometry, policies and typography | `pytest tests -m window -q` | 4 |
| layout | page and pane geometry pins across scale factors | `pytest tests -m layout -q` | 17 |
| splitter | splitter geometry, gestures and profiling | `pytest tests -m splitter -q` | 4 |
| gate | gate scripts, audits and their self-test | `pytest tests -m gate -q` | 10 |
| contracts | static source invariants and structural pins | `pytest tests -m contracts -q` | 18 |
| inference | torch/ncnn models, int8, reuse and frame math | `pytest tests -m inference -q` | 21 |
| deck | pipeline deck, stage cards and tiles | `pytest tests -m deck -q` | 10 |
| assets | shipped binary assets and their licenses | `pytest tests -m assets -q` | 2 |
| telemetry | log streams, telemetry record meanings and status | `pytest tests -m telemetry -q` | 6 |
| tools | standalone CLI/dev tools checked without importing the app | `pytest tests -m tools -q` | 4 |

Boundaries are decided by what a file's first test imports and asserts, not by the basename. `test_window_scale.py` is
a `window` test (shell geometry across factors), `test_preview_band.py` is a `preview` test (the stacked preview band),
and the `test_proc_page_*.py` family is `layout` (measured layout cells). Where a file spans two subjects, the type
follows its assertions: `test_preview_seek_held.py` is `seek` (it pins a published target frame), and
`test_preview_timeline_drag.py` is `seek` (it pins one ask at the pressed fraction), while both stay `preview`-adjacent
in subject matter. A file is never split across types.

## The orthogonal `slow` shelf

`slow` is **not** a type. It is the set of files whose measured wall time earns exclusion from the everyday gate —
every file below costs seconds per case and most build the real shell and render it. A slow preview file keeps
`preview` *and* carries `slow`, so `-m preview` still sees it and `-m "not slow"` still drops it.

The name is exactly `slow`, not `tier-slow` or `wallclock`: the fast gate is the literal expression `-m "not slow"`.
A second name would sit outside that expression and never be deselected. The gate test below checks that this table
lists exactly the entries in `SLOW_FILES` with their declared types.

| file | type | measured reason |
| --- | --- | --- |
| `test_proc_page_layout_modes.py` | layout | 17.9 s: every measured layout cell |
| `test_preview_splitter.py` | splitter | 16.8 s |
| `test_splitter_live_preview.py` | splitter | 15.3 s, one case at 9.6 s |
| `test_control_verbs_invariants.py` | control | 11.5 s, one case at 6.4 s |
| `test_preview_seek_held.py` | seek | 10.2 s |
| `test_splitter_drag_cost.py` | splitter | 10.2 s |
| `test_proc_page_scale.py` | layout | 9.7 s |
| `test_window_scale.py` | window | 8.3 s |

## Adding a test file

A new `tests/<type>/test_*.py` inherits **no** type automatically. It gets one only by being listed in `TYPE_MARKERS`
in `tests/conftest.py` in the same change that adds the file; if it is expensive, also list it in `SLOW_FILES`. The
hook never fails collection for an unlisted file — instead `tests/gate/test_tier_markers.py` fails, naming the file
without a type, the dead table entry, the unregistered marker, a missing documentation row, or a stale count/slow
table entry. Do not introduce an `unclassified` bucket: the taxonomy has no such type, and every file on disk has a
real subject.

## Why no pytest plugins here

This repo deliberately has no `pytest-randomly`, `pytest-timeout` or `pytest-xdist`: the interpreter carries `pytest`
and nothing else, so a copied `--randomly-seed=...` / `--timeout=...` would kill every run before collection.
`pytest.ini` documents this. In place of `pytest-timeout`, `tests/conftest.py` arms a stdlib
`faulthandler.dump_traceback_later()` per test (`RVE_TEST_HANG_S`, default 300 s) which prints every thread's stack on
overrun and never fails the test. Collection order is already deterministic, so nothing has to be pinned.

## Performance benchmarks

This page covers the test suite only. Performance measurement, the TensorRT-RTX vs standard TensorRT
auto-selection map and the stack-update benchmark gate live in [BENCHMARKING.md](BENCHMARKING.md).
