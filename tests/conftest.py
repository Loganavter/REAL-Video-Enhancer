"""Make the suite runnable from any directory: the repo root, the backend package, and the harness.

The tests import three roots: ``harness.*`` (from the repository root), ``backend.src.*`` (from the
root) and ``src.*`` (the backend package itself, i.e. ``backend/`` on the path). Before this file
existed each invocation carried its own ``PYTHONPATH``, which is why the same suite was green in one
shell and an ImportError in another.

It also owns the two guards that would otherwise need plugins this interpreter does not have
(plan-rve-transfer-blinktable-2026-11-21 §3, correction 1):

* **process-wide Qt state** - ``QT_QPA_PLATFORM`` is pinned to ``offscreen`` before any test imports
  Qt, a session ``qapp`` fixture hands out the one ``QApplication``, and every test's teardown sweeps
  the top-level widgets it left behind and flushes their posted ``DeferredDelete`` events (offscreen
  never runs deferred deletes on its own). Qt is imported **inside** the fixtures, never at module
  scope, so a cell whose interpreter has no PySide6 skips instead of failing collection.
* **hangs** - an autouse fixture arms ``faulthandler.dump_traceback_later()`` for ``RVE_TEST_HANG_S``
  seconds (default 300) and cancels it in teardown. That is the stdlib stand-in for
  ``pytest-timeout``: it only prints every thread's stack, it never fails or aborts a test. The dump
  goes to a dup of the real stderr, because pytest's default ``--capture=fd`` would otherwise swallow
  it into the per-test buffer the moment the test finishes.
"""
import faulthandler
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

for _path in (_ROOT, os.path.join(_ROOT, "backend")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# THE SUITE'S MODULES SHARE ONE NAMESPACE. The suite lives in `tests/<type>/`, and several files import a
# sibling test module by its BARE name (`from test_preview_owner import TABLE` - the convention the flat
# layout had). Basenames are unique across the suite (`TYPE_MARKERS` is keyed by one), so putting every group
# directory on the path keeps that convention true wherever a module sits, in one place instead of a
# `sys.path` line in each consumer.
_SUITE = os.path.dirname(os.path.abspath(__file__))
for _group in sorted(os.listdir(_SUITE)):
    _path = os.path.join(_SUITE, _group)
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)

# Before anything imports Qt: an unset platform would make a headless run try (and fail) to reach a
# real display. `setdefault` keeps a caller's explicit choice (e.g. a private Xvfb for a capture).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# `src/Util.py` imports py-cpuinfo, which the app's venv carries and this interpreter does not: without a stub,
# `from src.ui.tabs.SettingsTab import ...` is a collection ERROR rather than a test. Only `brand_raw` is ever read.
if "cpuinfo" not in sys.modules:
    import types as _types

    _cpuinfo = _types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda: {"brand_raw": "unknown"}
    sys.modules["cpuinfo"] = _cpuinfo

# `pypresence` is the same story, one hop further: `capture_server` imports `ProcessTab`, which imports `DiscordRPC`,
# which imports it - so a file that never mentions Discord still needs the stub. Stated ONCE here rather than per test
# module: a per-module stub only helps the modules whose collection comes first, and grouping the suite moved
# `tests/control` ahead of the ones that used to stub it (measured 2026-12-11: `test_control_job_verb` failed alone
# with ModuleNotFoundError).
if "pypresence" not in sys.modules:
    import types as _types

    _presence = _types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

# `resources_rc` is pyside6-rcc's generated module: a source checkout (and a worker cell) has the `.qrc` but not the
# compiled module, so a page import is a collection ERROR that depends on which test file happened to stub it first.
# The layout tests each stub it locally; doing it once here makes every file runnable on its own.
if "resources_rc" not in sys.modules:
    import types as _types

    sys.modules["resources_rc"] = _types.ModuleType("resources_rc")

#: ``faulthandler.dump_traceback_later`` default, overridable so the hang probe can use 1 s.
HANG_SECONDS = 300


def _hang_fd(config):
    """A dup of the real stderr, so the dump is visible even though pytest captures fd 2.

    ``--capture=fd`` (pytest's default) points fd 2 at a per-test temp file, so a dump written to
    ``sys.stderr`` is swallowed when the test later passes - measured on this repo: the guard fired,
    the stack went into the capture buffer, and the run printed nothing. Suspending capture for the
    single ``dup`` gives a descriptor that keeps pointing at the terminal, so the stack shows up
    live. ``None`` means "no usable descriptor": faulthandler then falls back to fd 2.
    """
    global _HANG_FD
    if _HANG_FD is None:
        capman = config.pluginmanager.getplugin("capturemanager")
        disabled = getattr(capman, "global_and_fixture_disabled", None)
        try:
            if disabled is None:
                _HANG_FD = os.dup(2)
            else:
                with disabled():
                    _HANG_FD = os.dup(2)
        except (AttributeError, OSError, ValueError):
            _HANG_FD = -1
    return None if _HANG_FD == -1 else _HANG_FD


_HANG_FD = None


def _hang_seconds() -> float:
    """``RVE_TEST_HANG_S`` in seconds, falling back to the default on a value faulthandler would refuse."""
    try:
        return max(1.0, float(os.environ.get("RVE_TEST_HANG_S", HANG_SECONDS)))
    except ValueError:
        return float(HANG_SECONDS)


def _qt_widgets():
    """The QtWidgets module, or ``None`` when this interpreter has no PySide6 - never an import error."""
    try:
        from PySide6 import QtWidgets
    except Exception:  # ImportError, but a broken/absent plugin platform is the same verdict here
        return None
    return QtWidgets


def pytest_configure(config):
    """Name the interpreter pair whose Qt build corrupts the GC - before a run dies with no explanation.

    Measured 2026-11-24 with a forced `gc.collect()` after every test: CPython 3.12 + PySide6 6.8.0.2 (the REAL-2
    bundled interpreter) segfaults inside CPython's own collector (`move_unreachable` -> `visit_reachable` ->
    `_PyObject_IS_GC` on a tuple holding a stack address) at 3 of 3 runs, while CPython 3.14 + PySide6 6.12 (the system
    interpreter) runs the same suite clean at 2 of 2. Nothing in this tree is implicated - but a suite that dies at GC
    is unreadable, and the failure looks like a flake. Run the Qt suite under the system interpreter and the backend
    suite under the bundled one (it carries torch); this warning exists so nobody has to rediscover that.
    """
    import sys

    try:
        import PySide6
    except ImportError:
        return
    if sys.version_info[:2] == (3, 12) and PySide6.__version__ == "6.8.0.2":
        print(
            "\nWARNING conftest: Qt 6.8.0.2 on CPython 3.12 segfaults inside CPython's GC (measured 3/3 runs). "
            "Run this suite under the system python3 (Qt 6.12) and keep the bundled interpreter for backend/tests.\n",
            file=sys.stderr, flush=True)


def _rebind_app_src_modules() -> None:
    """Bind `src.constants` and `src.version` to the APP's modules (see the docstring below).

    Both names exist in this tree and in `backend/src/`, and the path order puts the backend first. The app's modules
    work around that by dropping the cache entry and re-importing under the app root - but the re-import is a NO-OP
    when the module that pulls them (`src.ui.tabs.ProcessTab`) is already cached, so the entry stays ABSENT and the next
    lazy import binds the backend's: `from src.constants import BACKEND_PATH` then raises inside whatever test runs
    later (measured 2026-12-11, after the suite was grouped: the folder-add test failed with exactly that ImportError,
    and only in a full run).
    """
    import importlib

    stored = list(sys.path)
    for name in ("src.constants", "src.version"):
        app_file = os.path.join(_ROOT, "src", name.split(".")[1] + ".py")
        current = sys.modules.get(name)
        if current is not None and os.path.abspath(getattr(current, "__file__", "") or "") == app_file:
            continue
        try:
            sys.path.insert(0, _ROOT)
            sys.modules.pop(name, None)
            importlib.import_module(name)
        except Exception:
            pass
        finally:
            sys.path[:] = stored


@pytest.fixture(autouse=True)
def _app_src_modules_bound():
    """EVERY test starts with the app's `src.constants`/`src.version`, not whichever module a previous test left.

    The collection hook below binds them once; a test that pops the entry mid-run (twenty modules do, in their
    module-level preamble, and two do it inside a test body) can leave it absent for everything after it, so the
    fixture states the invariant on the clock every test already runs on. One `sys.modules` lookup when nothing moved.
    """
    _rebind_app_src_modules()
    yield


def pytest_collection_finish(session):
    """Re-bind `src.constants` to the APP's module once every test module is imported.

    Both the app (`src/constants.py`) and the backend (`backend/src/constants.py`) are namespace submodules named
    `src.constants`, and the path setup above resolves the backend's first. The app's modules each work around that
    by dropping the cache entry and importing under the app root - but a module that drops it LAST leaves no entry,
    and the next lazy import (`src.ui.render.render_command` -> `..constants`) then binds the BACKEND's module, which has no
    `BACKEND_PATH`. Which module is last depends on the file list, so a run that adds one test file can move the leak
    into a shard that previously healed itself (measured 2026-12-02: shard 0 of `run_suite_shards.sh 4` failed
    `test_display_wiring::test_the_process_tab_points_the_command_at_its_own_block` with `ImportError: cannot import
    name 'BACKEND_PATH' from 'src.constants'`).
    """
    _rebind_app_src_modules()


@pytest.fixture(scope="session")
def qapp():
    """One ``QApplication`` for the session, built on demand.

    Skipped - not failed - where PySide6 is missing: the toolkit-free half of this suite runs on an
    interpreter without it, and only the tests that ask for ``qapp`` need the widgets module.
    """
    QtWidgets = _qt_widgets()
    if QtWidgets is None:
        pytest.skip("PySide6 is not installed for this interpreter")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(scope="session", autouse=True)
def _qt_session_shutdown():
    """Report (and, when asked, close) what Qt still owns when the session ends.

    A ``QApplication`` that outlives the last test leaves Qt's own helper threads alive across interpreter
    finalization, which is the shape of the teardown crash seen on 2026-12-07: SIGSEGV inside ``Py_RunMain``
    with a Qt DBus thread still in ``QEventDispatcherGlib::processEvents`` -> ``QThread::exec``. The suite prints
    ``2806 passed`` and then exits 139, so the verdict a supervisor reads is the exit code, not the summary.

    With ``RVE_TEST_QT_SHUTDOWN_LOG=1`` it prints what is still alive at session end; that is the observation,
    and it costs nothing when the variable is unset.
    """
    yield
    QtWidgets = _qt_widgets()
    app = QtWidgets.QApplication.instance() if QtWidgets is not None else None
    log_path = os.environ.get("RVE_TEST_QT_SHUTDOWN_LOG")
    if log_path:
        # A FILE, not stdout: pytest captures stdout/stderr, so a print here is swallowed exactly when the
        # observation matters (a green run shows nothing, a crashing run shows nothing either). The file survives
        # the segfault, which is what makes it evidence.
        import threading
        alive = [f"{t.name}{'(daemon)' if t.daemon else ''}" for t in threading.enumerate()
                 if t is not threading.main_thread()]
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(f"app={'present' if app is not None else 'absent'} threads_still_alive={alive}\n")
    if app is None:
        return
    try:
        from PySide6.QtCore import QEvent
        for widget in app.topLevelWidgets():
            widget.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        app.quit()
        app.processEvents()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _qt_toplevel_sweep():
    """Delete the top-level widgets a test leaves behind and flush their deferred deletes.

    Offscreen Qt never processes ``DeferredDelete`` on its own, so a widget that a test called
    ``deleteLater()`` on (or never closed) stays alive past the test and leaks into the next one -
    the classic "green alone, red in the suite" shape. Only runs where Qt is importable, and only
    at teardown, so it changes neither collection nor ordering.
    """
    yield
    QtWidgets = _qt_widgets()
    if QtWidgets is None:
        return
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    from PySide6.QtCore import QEvent

    for widget in app.topLevelWidgets():
        try:
            widget.deleteLater()
        except RuntimeError:  # already deleted by its owner; nothing left to sweep
            pass
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture(autouse=True)
def _hang_guard(request):
    """Print the stack of every thread when a test overruns; never fail it.

    ``repeat=False`` means one dump, then the run continues: this is a diagnostic for a wedged
    run, not a timeout that kills the test (there is no ``pytest-timeout`` here to do that).
    """
    seconds = _hang_seconds()
    fd = _hang_fd(request.config)
    if fd is None:
        faulthandler.dump_traceback_later(seconds, repeat=False)
    else:
        faulthandler.dump_traceback_later(seconds, repeat=False, file=fd)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


# --- the retired "no presenter" fallback (wave W3b) ---------------------------------------------------------
#
# `ProcessTab._decide_frame` used to answer `None` for a page with no `ShadowEngine`, and the frame routes then kept
# the page's OLDER gates. A hand-built harness page took that branch silently, so a double that never built a presenter
# read exactly like a migrated one. The wave migrates those doubles and then deletes the fallback. Until it does, this
# gate makes the fallback VISIBLE: a test in a migrated directory whose page answered `None` fails, named.

#: The test directories already migrated onto a real presenter. Grows one directory per migration commit; becomes
#: `("tests",)` before the fallback is deleted. An empty tuple means "nothing migrated yet" (the gate is inert).
MIGRATED_NO_FALLBACK_DIRS: tuple[str, ...] = ("tests/preview", "tests/queue", "tests/seek", "tests/video", "tests/control", "tests/settings")

#: Tests that exercise the no-presenter path ON PURPOSE, with the reason. A named allowance, never a wildcard:
#: `test_preview_shadow.py` is the file the plan retires together with the fallback (it compares the two decisions).
NO_FALLBACK_EXEMPT: frozenset[str] = frozenset({
    "tests/preview/test_preview_shadow.py",
    # The boundary gate's own mechanism row: it drives a page with no presenter to prove the counter fires, and in
    # the last commit it asserts the same page RAISES instead. It is the pin of the gate, not a migrated double.
    "tests/contracts/test_preview_boundary.py::test_a_page_with_no_presenter_is_counted_as_the_retired_fallback",
})


def _node_file(node) -> str:
    """The repo-relative test file of one collected item (`tests/<type>/<file>.py`), POSIX separators."""
    return str(getattr(node, "nodeid", "")).split("::", 1)[0].replace(os.sep, "/")


@pytest.fixture(autouse=True)
def _no_presenter_fallback(request):
    """Fail a test in a migrated directory when its page took `_decide_frame`'s "no presenter" answer.

    The counter is process-wide and monotonic, so the window is the test's own: the delta must be zero. An empty
    `MIGRATED_NO_FALLBACK_DIRS` keeps the gate inert until the first migration commit arms it.
    """
    name = _node_file(request.node)
    if (not MIGRATED_NO_FALLBACK_DIRS or name in NO_FALLBACK_EXEMPT
            or not any(name.startswith(directory + "/") for directory in MIGRATED_NO_FALLBACK_DIRS)):
        yield
        return
    from src.ui.tabs.ProcessTab import no_presenter_verdicts

    before = no_presenter_verdicts()
    yield
    after = no_presenter_verdicts()
    assert after == before, (
        f"{request.node.nodeid} is in a migrated directory but its page took `_decide_frame`'s "
        f'"no presenter" fallback {after - before} time(s): give the double a real engine/port setup '
        f"instead of letting the page keep its older gates")


# --- markers, assigned from the file path -------------------------------------------------------------------
#
# The technique measured in BlinkTable's suite: the everyday gate runs a TIER, not the whole world, and the tier is a
# property of the FILE, so a new test inherits it instead of relying on a decorator somebody has to remember.
# There are two independent axes now:
#
# * `TYPE_MARKERS` - exactly ONE subject per file (`-m preview`, `-m render`, `-m queue`, ...), derived from what the
#   first test in each file actually imports and asserts, not from the basename alone;
# * `SLOW_FILES` - the orthogonal wall-time shelf from the junit of the full run (2681 tests / 350 s), opt out with
#   `-m "not slow"`. A slow file keeps its subject marker as well. The marker is spelled exactly `slow`: a second name
#   (`tier-slow`) would sit outside `-m "not slow"` and silently never be excluded (measured while writing this:
#   11 marked files, 7 tests deselected).
#
# Both tables are keyed by BASENAME, and `test_*` files are grouped into their type's directory under `tests/`.
# A test file inherits its type ONLY by being listed
# here; `test_tier_markers.py` pins the table against the tree.
TYPE_MARKERS: dict[str, str] = {
    "test_app_nav_canvases.py": "nav",
    "test_app_nav_islands_rows.py": "nav",
    "test_app_nav_pages.py": "nav",
    "test_app_nav_walk.py": "nav",
    "test_app_navigation_rail.py": "nav",
    "test_app_navigation_switch.py": "nav",
    "test_auto_gate.py": "inference",
    "test_backend_undefined_names.py": "contracts",
    "test_app_undefined_names.py": "gate",
    "test_bare_variant.py": "ui",
    "test_bench_tool.py": "harness",
    "test_border_detect.py": "video",
    "test_borders_line.py": "video",
    "test_bundled_fonts.py": "assets",
    "test_capture_walk_restore.py": "control",
    "test_check_report_locators.py": "gate",  # also slow
    "test_check_translations.py": "gate",
    "test_color_pipe.py": "render",
    "test_colour_tags.py": "render",
    "test_combo_heights.py": "ui",
    "test_compare_controller.py": "preview",
    "test_compare_presentation.py": "preview",
    "test_compare_source_lag.py": "preview",
    "test_control_channel_encoding.py": "control",
    "test_control_channel_optin.py": "control",
    "test_control_combo_verb.py": "control",
    "test_context_menu_surfaces.py": "ui",
    "test_control_focus_verb.py": "control",
    "test_control_input_verb.py": "control",
    "test_control_job_verb.py": "control",
    "test_control_preview_verb.py": "control",
    "test_control_scale_verb.py": "control",
    "test_control_start_refusal.py": "control",
    "test_control_verbs_invariants.py": "control",  # also slow
    "test_control_walk_contract.py": "control",
    "test_control_wheel_verb.py": "control",
    "test_input_probe_async.py": "ui",
    "test_custom_model_import_row.py": "settings",
    "test_custom_model_nav_rows.py": "settings",
    "test_debug_keys.py": "ui",
    "test_deck_wiring.py": "deck",
    "test_dialog_text_contract.py": "ui",
    "test_disabled_underline.py": "ui",
    "test_display_box.py": "video",
    "test_display_bridge.py": "preview",
    "test_display_channel.py": "video",
    "test_display_wiring.py": "video",
    "test_download_scale.py": "layout",
    "test_draw_half_truth.py": "preview",
    "test_encoder_command_colors.py": "render",
    "test_encoder_command_row.py": "layout",
    "test_encoder_command_takeover.py": "settings",
    "test_encode_plan.py": "settings",
    "test_ffmpeg_call_sites.py": "gate",
    "test_source_facts_agreement.py": "gate",
    "test_encoder_row_label.py": "layout",
    "test_encoder_speed_row.py": "settings",
    "test_evidence_artifacts.py": "gate",
    "test_evidence_records.py": "harness",
    "test_fade_effect_cleanup.py": "ui",
    "test_fast_seek.py": "video",
    "test_file_bridge.py": "preview",
    "test_font_family_switch.py": "settings",
    "test_fps_series_counter.py": "render",
    "test_frame_names.py": "video",
    "test_frame_pts_identity.py": "video",
    "test_fused_tail.py": "inference",
    "test_gate_selftest.py": "gate",  # also slow
    "test_general_settings_info.py": "settings",
    "test_general_tab_fit.py": "layout",
    "test_gpu_pacing.py": "inference",
    "test_harness_db.py": "harness",
    "test_harness_evidence.py": "harness",
    "test_harness_paths.py": "harness",
    "test_harness_redteam.py": "harness",
    "test_harness_source.py": "harness",
    "test_harness_verdicts.py": "harness",
    "test_hop_fuse2_contract.py": "inference",
    "test_head_pad.py": "inference",
    "test_hide_int8_lookup.py": "settings",
    "test_home_text_face.py": "ui",
    "test_i18n_settings_tooltips.py": "settings",
    "test_i18n_switch.py": "settings",
    "test_inference_limit.py": "inference",
    "test_ingest.py": "harness",
    "test_int8_availability.py": "inference",
    "test_int8_body_flags.py": "inference",
    "test_int8_body_shape.py": "inference",
    "test_int8_probe_modes.py": "inference",
    "test_int8_smoothing.py": "inference",
    "test_interp_factor.py": "inference",
    "test_layout_policy.py": "layout",
    "test_layout_scale.py": "layout",
    "test_log_live_status.py": "telemetry",
    "test_log_policy.py": "telemetry",
    "test_log_rotation.py": "telemetry",
    "test_mcp_server.py": "tools",
    "test_model_import_live.py": "app",
    "test_nav_debug_hud.py": "nav",
    "test_nav_suppressions.py": "gate",
    "test_navigation_audit.py": "gate",
    "test_output_colour_bsf.py": "render",
    "test_output_name_tags.py": "render",
    "test_output_path_concat.py": "render",
    "test_output_path_owner.py": "render",
    "test_overwrite_asked_first.py": "contracts",
    "test_overwrite_asked_at_add.py": "queue",
    "test_page_fit_box.py": "layout",
    "test_page_geometry_pins.py": "layout",
    "test_page_handles.py": "contracts",
    "test_page_overflow.py": "layout",
    "test_page_plate.py": "gate",
    "test_pair_commit_counter.py": "preview",
    "test_pair_distance_cadence.py": "preview",
    "test_pair_writer.py": "preview",
    "test_parked_moment_production.py": "preview",
    "test_pause_answers_requests.py": "preview",
    "test_paused_shared_memory.py": "video",
    "test_pinned_payload.py": "inference",
    "test_pipeline_pane_fit.py": "layout",
    "test_playback_strip.py": "preview",
    "test_press_ticket.py": "seek",
    "test_preview_after_start.py": "preview",
    "test_preview_band.py": "preview",
    "test_preview_boundary.py": "contracts",
    "test_preview_capsule_geometry.py": "preview",
    "test_preview_column_rows.py": "nav",
    "test_preview_container.py": "render",
    "test_preview_contracts.py": "preview",
    "test_preview_controls.py": "preview",
    "test_preview_playhead_held.py": "preview",
    "test_rhi_standdown.py": "preview",
    "test_seek_past_band_shows_unprocessed.py": "preview",
    "test_preview_empty_gestures.py": "preview",
    "test_preview_gesture_zone.py": "preview",
    "test_preview_view_switch.py": "preview",
    "test_preview_engine.py": "preview",
    "test_preview_decision.py": "preview",
    "test_preview_facts.py": "preview",
    "test_preview_feed.py": "preview",
    "test_preview_frame_on_demand.py": "preview",
    "test_preview_host.py": "preview",
    "test_preview_identity.py": "preview",
    "test_preview_inputs.py": "preview",
    "test_preview_keyboard.py": "preview",
    "test_preview_minify_rhi.py": "preview",
    "test_preview_owner.py": "preview",
    "test_preview_picture_ownership.py": "preview",
    "test_preview_seek_held.py": "seek",  # also slow
    "test_preview_session.py": "preview",
    "test_preview_shadow.py": "preview",
    "test_preview_sink.py": "preview",
    "test_preview_splitter.py": "splitter",  # also slow
    "test_preview_state_matrix.py": "preview",
    "test_preview_state_tick.py": "preview",
    "test_preview_stop_clears_pane.py": "preview",
    "test_preview_telemetry.py": "telemetry",
    "test_preview_timeline_drag.py": "seek",
    "test_preview_ui_image.py": "preview",
    "test_preview_yuv.py": "preview",
    "test_proc_page_layout_modes.py": "layout",  # also slow
    "test_proc_page_scale.py": "layout",  # also slow
    "test_process_readouts_language.py": "settings",
    "test_process_column_plates.py": "ui",
    "test_process_tab_queue_start.py": "queue",
    "test_psnr_report.py": "render",
    "test_quality_preset.py": "inference",
    "test_queue_header_strip.py": "queue",
    "test_queue_menu.py": "queue",
    "test_queue_menu_toggle.py": "queue",
    "test_queue_pane.py": "queue",
    "test_queue_pane_compare.py": "queue",
    "test_queue_pane_controller.py": "queue",
    "test_queue_preview_card.py": "queue",
    "test_queue_properties.py": "queue",
    "test_queue_properties_chart.py": "queue",
    "test_queue_properties_finished.py": "queue",
    "test_queue_row_properties.py": "queue",
    "test_queue_row_status.py": "queue",
    "test_hang_stack.py": "app",
    "test_queue_rows_content_height.py": "queue",
    "test_queue_rows_selection.py": "queue",
    "test_queue_task_state.py": "queue",
    "test_queue_previews.py": "queue",
    "test_queue_virtualisation.py": "queue",
    "test_queue_trace.py": "queue",
    "test_queue_layout_insets.py": "queue",
    "test_queue_start_overwrite.py": "queue",
    "test_rhi_backend_ladder.py": "preview",
    "test_reference_declarations.py": "gate",
    "test_reference_gate.py": "inference",
    "test_render_command.py": "render",
    "test_render_failure_text.py": "render",
    "test_render_input_refusal.py": "render",
    "test_render_job.py": "render",
    "test_render_jobs.py": "render",
    "test_reuse_shipped_truth.py": "render",
    "test_reuse_seed_shape.py": "render",
    "test_render_log.py": "telemetry",
    "test_render_queue.py": "queue",
    "test_render_queue_add_during_run.py": "queue",
    "test_render_queue_tab_rows.py": "queue",
    "test_render_row_geometry.py": "layout",
    "test_render_status_truth.py": "render",
    "test_renderer_mvp_none_guard.py": "contracts",
    "test_ribbon_reflow.py": "deck",
    "test_ribbon_stage_actions.py": "deck",
    "test_run_card_lifecycle.py": "queue",
    "test_run_report_chart.py": "queue",
    "test_scunet_window_attention.py": "inference",
    "test_seek_ceiling.py": "seek",
    "test_seek_display_close.py": "seek",
    "test_seek_e1_report.py": "seek",
    "test_seek_profile.py": "seek",
    "test_seek_reader.py": "seek",
    "test_settings_domain_matches_control.py": "settings",
    "test_settings_apply.py": "settings",
    "test_settings_harvest.py": "settings",
    "test_settings_gpu_ids.py": "settings",
    "test_settings_inline_rows.py": "settings",
    "test_settings_reset_guard.py": "settings",
    "test_settings_scale.py": "settings",
    "test_settings_store.py": "settings",
    "test_settings_tab_order.py": "settings",
    "test_settings_three_answers.py": "settings",
    "test_shutdown_threads.py": "app",
    "test_source_bit_depth.py": "video",
    "test_source_fps.py": "video",
    "test_splitter_drag_cost.py": "splitter",  # also slow
    "test_splitter_fixed_buffer.py": "splitter",
    "test_splitter_live_preview.py": "splitter",  # also slow
    "test_splitter_profile.py": "splitter",
    "test_splitter_profile_logging.py": "splitter",
    "test_source_frame_count.py": "video",
    "test_stage_cards_always_operable.py": "deck",
    "test_status_slot.py": "video",
    "test_step_widget_variants.py": "settings",
    "test_tab_plates.py": "ui",
    "test_tab_strip_fit.py": "layout",
    "test_tail_pacing_thread.py": "video",
    "test_tail_plays_at_original_speed.py": "preview",
    "test_tail_resume_from_playhead.py": "video",
    "test_tail_seek_atomic.py": "video",
    "test_telemetry_meanings.py": "telemetry",
    "test_temporal_correction.py": "inference",
    "test_ten_bit_rgb24.py": "video",
    "test_terminal_log.py": "telemetry",
    "test_theme_contrast.py": "ui",  # also slow
    "test_theme_switch_pages.py": "ui",
    "test_theme_switch_preview.py": "ui",
    "test_theme_switch_shell.py": "ui",
    "test_themed_icons.py": "ui",
    "test_thread_guard.py": "render",
    "test_tier_markers.py": "gate",
    "test_tile_anim_assets.py": "assets",
    "test_tile_preview.py": "deck",
    "test_tile_probe.py": "inference",
    "test_tiled_upscale.py": "inference",
    "test_toast_placement.py": "ui",
    "test_toolkit_boot.py": "ui",
    "test_toolkit_dialogs.py": "ui",
    "test_toolkit_native.py": "contracts",
    "test_transport_plate_padding.py": "layout",
    "test_transport_row_plate.py": "layout",
    "test_two_surfaces_rhi.py": "preview",
    "test_typography_scale.py": "ui",
    "test_ui_dump.py": "tools",
    "test_ui_gates.py": "gate",
    "test_ui_inspector.py": "tools",
    "test_ui_layout_diff.py": "tools",
    "test_ui_scale_row.py": "settings",
    "test_ui_theme.py": "ui",
    "test_unprocessed_preview.py": "preview",
    "test_use_case_present.py": "preview",
    "test_use_case_seek.py": "seek",
    "test_use_cases_startup.py": "app",
    "test_video_clock.py": "video",
    "test_video_decoder.py": "video",
    "test_video_encoder_catalog.py": "render",
    "test_video_frames.py": "video",
    "test_video_info_pipeline.py": "deck",
    "test_video_info_relayout.py": "layout",
    "test_video_preview_math.py": "preview",
    "test_video_preview_two_surfaces.py": "preview",
    "test_video_probe.py": "video",
    "test_video_scan.py": "video",
    "test_video_tail.py": "video",
    "test_vram_budget.py": "inference",
    "test_wait_for.py": "tools",
    "test_widget_tree_children.py": "ui",
    "test_window_geometry_persist.py": "window",
    "test_window_policies.py": "window",
    "test_window_scale.py": "window",  # also slow
    "test_window_typography.py": "window",
    "test_wsp_reading.py": "harness",
    "test_yuv8_pipe.py": "render",
}

# The orthogonal set: files that ALSO carry `slow` (measured wall time, not a subject).
SLOW_FILES: frozenset[str] = frozenset({
    "test_theme_contrast.py",  # 62 s before the per-variant cache, 34 s after - still the top file
    "test_proc_page_layout_modes.py",  # 17.9 s: every measured layout cell
    "test_preview_splitter.py",  # 16.8 s
    "test_splitter_live_preview.py",  # 15.3 s, one case at 9.6 s
    "test_gate_selftest.py",  # 12.4 s
    "test_control_verbs_invariants.py",  # 11.5 s, one case at 6.4 s
    "test_preview_seek_held.py",  # 10.2 s
    "test_splitter_drag_cost.py",  # 10.2 s
    "test_proc_page_scale.py",  # 9.7 s
    "test_window_scale.py",  # 8.3 s
    "test_check_report_locators.py",  # 4.6 s: shells out to the gate's CLI
})


def _has_marker(item, name: str) -> bool:
    """True when a (real or stand-in) item already carries `name`, so re-running the hook cannot duplicate it."""
    closest = getattr(item, "get_closest_marker", None)
    return closest is not None and closest(name) is not None


def pytest_collection_modifyitems(config, items) -> None:
    """Attach each item's type marker and, for SLOW_FILES, `slow`. Idempotent, never fails collection."""
    for item in items:
        path = getattr(item, "path", None)
        if path is None:
            continue
        basename = os.path.basename(str(path))
        marker = TYPE_MARKERS.get(basename)
        if marker is not None and not _has_marker(item, marker):
            item.add_marker(getattr(pytest.mark, marker))
        if basename in SLOW_FILES and not _has_marker(item, "slow"):
            item.add_marker(pytest.mark.slow)
