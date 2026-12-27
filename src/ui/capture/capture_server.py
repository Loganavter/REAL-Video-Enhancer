"""A long-lived capture server: boot the app once, then answer snapshot requests from disk.

Why: every measurement used to cost a full app start plus the backend settle (30-40 s) because the harness could only
talk to a process it had just launched. Iterating on one page meant paying that price per iteration, which is most of
the wall time of a migration session.

With ``RVE_UI_CAPTURE_SERVER=<dir>`` the app boots once, warms every page, writes ``<dir>/ready`` and then polls
``<dir>/request``. A request names the pages to capture (or ``all``); the server shows each, saves ``<page>.png`` and
``<page>.json`` into ``<dir>/<stamp>/`` and writes ``<dir>/done`` with that stamp. A single page then costs about a
second instead of a minute, and the process stays up for the next request.

The switch is OPT-IN (measured 2026-11-24): unset or empty means the channel is not installed at all, ``=1`` installs it
on the default drop box with no page walk, and a directory installs it there with the warm-up walk. An ordinary launch
must never create files in the tree or move the pages on its own - see :class:`Mode` for why the empty-but-exported
case was the one that looked like that.

Protocol (files, so any tool can drive it - see ``harness/scripts/ui_live.py``):

    request   "all" or "nav3-tab0,nav4"     written by the driver; may carry its answer id as `<verb>#<id>`
    requests/<id>  "<verb>"                  one file per request, the file name IS the id (see below)
    ready     ""                             written once, after the warm-up walk
    done      "<stamp>"                      written per request; the driver removes `request` first
    quit      ""                             asks the app to exit

Two request sources, one contract: **a request that reaches the intake is dispatched once or answered with an
error** - an empty file (a client writing in place truncates first) is left for the next tick, a request that stays
empty is rejected, and an unreadable verb is no longer a batch capture. The single `request` slot cannot hold two
writers inside one 120 ms poll, so a client that needs that guarantee publishes `requests/<id>` with
``write tmp; os.replace(tmp, final)``; the file name is its answer id and its content is the verb verbatim. The
legacy slot keeps working for every existing client (`ui_live.py shot`, `live.sh ask`, the MCP backend).

Why not a socket: the app may block its event loop in a modal dialog or a long paint; a file poll keeps the protocol
trivial and crash-safe (an unparsed request is answered, not mistaken for a page list).

**A control verb runs on the GUI thread, so it may never open a modal.** Every verb is dispatched from that thread's
timer, so a dialog entered by a verb parks the whole channel, not just the one request: measured 2026-11-27,
`start:render` clicked into `ProcessTab.run`'s overwrite question and afterwards `state:` and `grab:` timed out too
while the process still looked alive. The rule is therefore mechanical, not stylistic: a verb that would trigger a
question asks a non-modal predicate first, refuses with the dialog's own sentence, and lets the caller decide. The gate
is at the DISPATCH (`start_press_refusal`), where every verb passes, so a `click:` on the same button is refused too;
`start_render_job` asks the same predicate for the direct `start:render` path.

Two more rules this file is built around, each owned in one place:

* **A verb's `finished` is the JOB's, never a control's look.** `render:` and `preview:` both complete on
  `PreviewWatch` - the backend child's exit plus its file - because `ProcessTab.RENDER_CONTROLS` keeps the transport
  usable in `idle`, `running` AND `paused` (measured 2026-11-25/27: `finished: true` in ~1 s while the job ran 18-20 s).
* **One answer per request.** `dispatch` pushes the request's id while its handler runs (`_answering_id`), and a verb
  that answers from a TIMER carries its own id explicitly (`queue`/`render`/`preview`/`capture` take it as an
  argument). A verb that cannot answer writes a named error - silence is the one thing the contract forbids (measured
  2026-11-27: `capture:` wrote `done` and no answer at all, and a `queue:` answer landed in another request's file).
"""

from __future__ import annotations

import inspect
import json
import os
import time
from dataclasses import dataclass

from ..queue.service import OverwriteRequired


#: Where the channel lives when it is switched on without naming a directory: `<app root>/.rve-control`.
#: Relative to the running script, so a launch from any directory still gives one predictable drop box next to `log.txt`.
CONTROL_DIR_NAME = ".rve-control"

#: The switch. **Unset or empty means OFF**: this channel is a supervisor instrument, and an ordinary launch must not
#: create files in the tree or poll a drop box nobody asked for (`=0` is the explicit spelling of the same answer).
ENV_NAME = "RVE_UI_CAPTURE_SERVER"

#: Values that turn the channel on without naming a directory (`=1`). It does NOT walk the pages - see `Mode.walk`.
_ON_FLAGS = ("1", "true", "yes", "on")
_OFF_FLAGS = ("0", "false", "no", "off")


@dataclass(frozen=True)
class Mode:
    """Whether the channel is on, which drop box it uses, and whether it pays the warm-up walk before `ready`.

    `directory is None` means the default (`<app root>/.rve-control`). `walk` is true only for an explicit DIRECTORY:
    a capture run warms every page once so the first grab is settled, while a bare `=1` channel polls immediately and
    warms a page only when a request asks for it (a walk would switch pages under the user's hands).

    Why the enable flag is opt-in (measured 2026-11-24): an ordinary launch used to start the channel by default, and an
    empty-but-exported `RVE_UI_CAPTURE_SERVER=` (a leftover from a copied recipe) was read as "explicit directory" -
    the app then walked all 13 pages in the repo's `.rve-control` and printed `walk restored to page 2`, which looks
    like the app doing work on its own. Empty now means unset, and unset now means off.
    """

    on: bool
    directory: str | None
    walk: bool


def mode() -> Mode:
    """The channel's mode from `RVE_UI_CAPTURE_SERVER`; the single place the switch is parsed."""
    value = str(os.environ.get(ENV_NAME) or "").strip()
    lowered = value.lower()
    if not value or lowered in _OFF_FLAGS:
        return Mode(False, None, False)
    if lowered in _ON_FLAGS:
        return Mode(True, None, False)
    return Mode(True, value, True)


def control_root() -> str:
    """The request/reply directory: the directory the switch names, else `<app root>/.rve-control`."""
    channel = mode()
    if channel.directory:
        return channel.directory
    import sys

    script = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else os.getcwd()
    return os.path.join(os.path.dirname(script) or os.getcwd(), CONTROL_DIR_NAME)


def enabled() -> bool:
    """Off unless `RVE_UI_CAPTURE_SERVER` names a directory or an on-flag (`=1`).

    Why the instrument exists at all: automation through the keyboard was the wrong instrument on this host -
    `Ctrl+Shift+<letter>` is eaten by the input method (only the modifier's auto-repeats reached the app), so a probe
    the user pressed never ran. The reference host answers this with an always-available in-app control server
    (`QLocalServer` + JSON lines, the sibling app `src/core/control/server.py`); this is the same idea over a drop-box
    directory that needs no listener and no clipboard/grab. The harness passes the directory explicitly
    (`src/devtools/live/live.sh`, `harness/scripts/ui_live.py`), so opt-in costs the automation nothing.
    """
    return mode().on


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"


#: The legacy single request slot. Kept because every existing client writes it (`harness/scripts/ui_live.py`,
#: `src/devtools/live/live.sh ask`, the MCP backend, the supervisor's probes); a second client can overwrite it
#: inside one 120 ms tick, which is why `requests/` exists.
LEGACY_REQUEST_NAME = "request"
#: One file per request: `requests/<id>` - the file NAME is the id, and two clients publishing with
#: `write tmp; os.replace(tmp, final)` can never clobber each other.
REQUESTS_DIR_NAME = "requests"
#: How long an empty request file is left alone before it becomes a visible error. A client writing in place
#: truncates first, so the empty window is usually milliseconds; the grace only separates "still writing" from
#: "a client left an empty file behind".
EMPTY_REQUEST_GRACE_S = 2.0


def _read_request(path: str) -> str:
    """Read one request file without ever raising on its bytes.

    `errors="replace"` is the point: a verb carrying a path in a non-UTF-8 encoding used to raise
    `UnicodeDecodeError` out of `poll`, the timer was never rescheduled, and every later request went unanswered
    - an app that looks hung (measured 2026-11-24: `0xb7` in a Cyrillic path). A replacement character is a value
    the handler can report; an exception costs every request after it.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as request_file:
        return request_file.read()


def _discard(path: str) -> None:
    """Remove a request that has been answered. A failure leaves it for the next tick, never eats it silently."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _dispatch_safely(dispatch, verb: str, request_id: str | None, path: str) -> None:
    """Run one dispatch; a handler that raises must not abort the batch (this file is already off the disk)."""
    try:
        dispatch(verb, request_id)
    except Exception as exc:
        print(f"capture-server: {path} ({verb!r}) failed: {type(exc).__name__}: {exc}", flush=True)


def split_request_verb(wanted: str, request_id: str | None) -> tuple[str, str | None]:
    """The verb and its answer id, from the two request forms.

    `requests/<id>` carries the id in the FILE NAME and its content is the verb verbatim (so a `#` inside it, as in
    `preview:<clip>#model=custom`, is the verb's own). The legacy `request` slot carries it inside the text as
    `verb#<id>`. Parsed BEFORE the handler runs, so the id the answer binds to is the one THIS request carries - the
    `#` suffix used to be read inside `handle`, after the dispatch had already bound its (empty) answer id.
    """
    if request_id is None and "#" in wanted:
        verb, _, tail = wanted.rpartition("#")
        return verb.strip(), (tail.strip() or None)
    return wanted, request_id


def _answering_id(state: dict) -> str | None:
    """The id of the request whose handler is on the stack RIGHT NOW (None for the legacy slot / no handler).

    `dispatch` pushes the id before it runs a verb and pops it after, so a synchronous answer binds to the request that
    asked - not to "the most recent request", which is a different value the moment a handler pumps the event loop and
    the next request is dispatched inside it (measured 2026-11-27: a timer that was already due fired inside
    `QApplication.processEvents()` and the outer handler's answer inherited the newer id). A verb that answers from a
    TIMER has no handler on the stack when it answers, so it carries its own id in the payload instead.
    """
    stack = state.get("dispatching") or []
    return stack[-1] if stack else None


def _general_page(window):
    """The General settings page builder (owner of `video_info_text`), or None on an unbuilt tree.

    The pane is no longer one widget whose `toPlainText()` says "a video is loaded"; the page answers that question
    through its own API, so the probe walks shell -> process page -> general page instead of reading a control.
    """
    shell = getattr(window, "shell", None)
    return getattr(getattr(shell, "procPage_page", None), "generalSettings_page", None)


def _video_info_text(window) -> str:
    """The pane's nine rows as plain text, or "" when nothing is loaded (the probe's own question)."""
    page = _general_page(window)
    if page is None:
        return ""
    try:
        return str(page.video_info_text() or "")
    except Exception:
        return ""


def combo_overlay_answer(window, spec: str) -> dict:
    """What a ComboBox's dropdown is doing: the answer behind `combo:<objectName>[@open]`.

    Why this exists (2026-12-08). "The list does not open" has two very different causes that look identical on
    screen: the widget never opened it, or it opened it and the card is invisible (clipped, behind a sibling, or on a
    surface the compositor never shows). `state:` reports the FIELD only - the card is a separate widget owned by the
    toolkit - and a screenshot can only say "I see nothing", which is both of them. This splits them in one read.

    `@open` calls `showDropdown()` directly, so "the widget can open" is separate from "the press opened it": press the
    control, then ask WITHOUT `@open`, and `expanded` says which path ran. The occlusion datum is
    `QApplication.widgetAt()` at the card's own centre: when the card is shown but covered, that names what is on top.
    """
    from PySide6.QtWidgets import QApplication, QWidget

    name, _, action = spec.partition("@")
    matches = window.findChildren(QWidget, name.strip())
    target = next((candidate for candidate in matches if candidate.isVisible()),
                  matches[0] if matches else None)
    report = {"stamp": _stamp(), "kind": "combo", "target": name.strip(), "error": None,
              "opened_by": "request" if action.strip() == "open" else "nobody (read only)"}
    if target is None:
        report["error"] = "widget not found"
        return report
    report["class"] = type(target).__name__
    report["count"] = target.count() if hasattr(target, "count") else None
    report["enabled"] = bool(target.isEnabled())
    report["expanded_before"] = bool(getattr(target, "_expanded", False))
    if action.strip() == "open":
        opener = getattr(target, "showDropdown", None)
        if not callable(opener):
            report["error"] = "not a combo (no showDropdown)"
        else:
            # TRACE THE CLOSE, not just the state: "it opened and something closed it" is the report this verb exists
            # for, and the caller of the close is the whole answer. `hideDropdown` is wrapped on the INSTANCE for the
            # duration, so every path that ends the list (the field's own toggle, the overlay's outside-press/focus-out
            # handler, a repopulate that calls `clear()`, a language/scale pass) is recorded with its stack.
            import traceback as _traceback

            hide_calls: list[dict] = []
            original_hide = getattr(target, "hideDropdown", None)
            if callable(original_hide):
                def _traced_hide(*_args, **_kwargs):
                    frame_stack = _traceback.extract_stack()[:-1][-7:]
                    hide_calls.append({"while": "open" if getattr(target, "_expanded", False) else "already closed",
                                       "stack": [f"{frame.name}:{frame.lineno}" for frame in frame_stack]})
                    return original_hide(*_args, **_kwargs)

                target.hideDropdown = _traced_hide
            try:
                opener()
                report["expanded_immediate"] = bool(getattr(target, "_expanded", False))
                for _ in range(6):
                    QApplication.processEvents()
            finally:
                if callable(original_hide):
                    try:
                        del target.hideDropdown
                    except AttributeError:
                        pass
            report["hide_calls"] = hide_calls
    report["expanded"] = bool(getattr(target, "_expanded", False))
    overlay = getattr(target, "_overlay", None)
    if overlay is None:
        report["overlay"] = None
        return report
    parent = overlay.parentWidget()
    geometry = overlay.geometry()
    window_of_card = overlay.window()
    centre_global = overlay.mapToGlobal(overlay.rect().center())
    top = QApplication.widgetAt(centre_global)
    report["overlay"] = {
        "id": int(id(overlay)),
        "visible": bool(overlay.isVisible()),
        "hidden": bool(overlay.isHidden()),
        "geometry": list(geometry.getRect()),
        "parent": type(parent).__name__ if parent is not None else None,
        "parent_name": parent.objectName() if parent is not None else None,
        "parent_visible": bool(parent.isVisible()) if parent is not None else None,
        "inside_parent": bool(parent.rect().contains(geometry)) if parent is not None else None,
        # Where the card's middle lands on screen, and what Qt says is drawn there. An empty region means the card is
        # fully clipped by an ancestor; a different widget at its centre means it is occluded.
        "centre_global": [centre_global.x(), centre_global.y()],
        "visible_region_empty": bool(overlay.visibleRegion().isEmpty()),
        "at_centre": ({"class": type(top).__name__, "name": top.objectName() or None,
                       "visible": bool(top.isVisible())} if top is not None else None),
        "window": type(window_of_card).__name__ if window_of_card is not None else None,
        "window_active": bool(window_of_card.isActiveWindow()) if window_of_card is not None else None,
        # Stacking inside the parent: `raise_()` should leave the card last, i.e. the highest sibling.
        "sibling_index": (parent.children().index(overlay) if parent is not None
                          and overlay in parent.children() else None),
        "sibling_count": len(parent.children()) if parent is not None else None,
    }
    return report


def page_request_error(wanted: str, known_pages) -> str | None:
    """The sentence `handle()`'s fallthrough must answer with, or None when `wanted` IS a page request.

    The fallthrough used to be `capture(wanted)`, and `capture("")` means "every page": a request file caught in
    its truncate-then-write window was not merely lost, it ran a full batch capture (measured 2026-11-24). An
    empty or unparseable verb answers an error bound to its id instead. A partly known list stays a capture
    request: `capture()` answers with the pages it could name and its payload lists them, so the dropped name is
    visible to the client.
    """
    if not wanted.strip():
        return "empty request - nothing was dispatched (the file was probably still being written)"
    if wanted.strip() == "all":
        return None
    names = [part.strip() for part in wanted.split(",") if part.strip()]
    if any(name in known_pages for name in names):
        return None
    return (f"unknown request {wanted!r}: expected 'all', a page name ({', '.join(known_pages)}) "
            f"or a verb such as state:, click:, preview:, render:, queue:, start:")


def grab_answer(window, spec: str, root: str) -> dict:
    """`grab:<path>` grabs the WINDOW; `grab:<path>@<objectName>` grabs ONE WIDGET - and always ANSWERS.

    The second form exists because a picture's quality cannot be measured through a window crop. A QRhi surface is
    REFUSED, not attempted: `QWidget.grab()`/`grabFramebuffer()` wait for a paint on the thread serving the request, so a
    paused pane parks the whole channel (measured 2026-11-24 and again 2026-11-27). Every failure - no such widget, an
    exception from a stale C++ object, a failed save - comes back as an `error` in the answer, never as silence.
    """
    report = {"stamp": _stamp(), "kind": "grab", "path": None, "saved": False, "widget": None, "size": None,
              "error": None}
    try:
        from PySide6.QtWidgets import QWidget      # the file imports it locally everywhere; this branch needed it too

        target, _, widget_name = spec.partition("@")
        target = target.strip() or os.path.join(root, f"grab-{_stamp()}.png")
        report["path"] = target
        report["widget"] = widget_name.strip() or None
        os.makedirs(os.path.dirname(target) or root, exist_ok=True)
        subject = window
        if widget_name:
            found = window.findChild(QWidget, widget_name.strip())
            if found is None:
                report["error"] = f"no widget named {widget_name.strip()!r}"
                return report
            subject = found
        grab_frame = (getattr(subject, "grabFramebuffer", None)
                      or getattr(subject, "grabFrame", None))
        if callable(grab_frame) or _is_rhi_widget(subject):
            report["error"] = ("a QRhiWidget's frame cannot be grabbed from this channel: its frame call waits for a "
                               "paint on the thread serving the request, so a paused pane parks the channel. Use "
                               "window_screenshot for screen truth, or the pane's draw telemetry for geometry.")
            return report
        pixmap = subject.grab()
        report["saved"] = bool(pixmap.save(target))
        report["size"] = [pixmap.width(), pixmap.height()]
    except Exception as exc:                       # a verb answers, always
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def _is_rhi_widget(widget) -> bool:
    """Is this a QRhi surface? A class check, because the frame method's NAME has moved between Qt versions."""
    try:
        from PySide6.QtWidgets import QRhiWidget
    except Exception:
        return False
    return isinstance(widget, QRhiWidget)


def start_render_job(window) -> dict:
    """Start the queue's render the way the user's button does, and answer what happened.

    Why this exists: the queue's live proof (2026-11-26) could add a row and select it, but nothing could START a job -
    the transport button lives on another tab and a synthetic click does not satisfy its hit test, so `state:preview` on
    a queue item could only ever read `kind=none`. The verb drives the SAME control the user presses
    (`startRenderButton.click()`, the entry the preview verb already uses), never a second start path, and refuses when
    the render is not idle - the button is a play/pause/resume toggle, so a click while running would silently PAUSE.

    **A control verb runs on the GUI thread, so it may never open a modal.** Measured 2026-11-27 on a leased display:
    this verb clicked, `ProcessTab.run` ran synchronously, `checkForOverwrite` -> `askForOverwrite` opened the overwrite
    question, and because nobody can dismiss a dialog on an unattended display the GUI thread parked in it - the verb
    answered nothing and EVERY later verb (`state:`, `grab:`) timed out too, while the process still looked alive.
    The click therefore only happens when that question would NOT appear: `ProcessTab.would_ask_for_overwrite` /
    `overwrite_prompt_path` is asked FIRST, and a would-be prompt is refused with the dialog's own sentence as the
    error. The caller decides (remove the file, choose another output, or ask a person).
    """
    report = {"stamp": None, "kind": "job", "started": False, "method": None, "render_state": None,
              "queue_rows": None, "output": None, "error": None}
    tab = getattr(window, "processTab", None)
    if tab is None:
        report["error"] = "no process tab"
        return report
    state = str(getattr(tab, "_render_state", "idle") or "idle")
    report["render_state"] = state
    queue = getattr(window, "renderQueue", None)
    try:
        report["queue_rows"] = len(queue.getQueue()) if queue is not None else None
    except Exception:
        report["queue_rows"] = None
    if state != "idle":
        report["error"] = f"the render is {state!r}; start:render starts an idle queue (pause/resume are the button)"
        return report
    proc = getattr(getattr(window, "page_handles", None), "proc", None)
    button = getattr(proc, "startRenderButton", None)
    if button is None:
        report["error"] = "no startRenderButton on this page"
        return report
    # The modal gate. Local import: the channel is also used without a tab (harness scripts), and this is the only verb
    # that needs the tab's overwrite half. The sentence and the shape come from the shared refusal
    # (`_start_refusal_payload`), so this path and the dispatch gate cannot drift.
    from ..tabs.ProcessTab import overwrite_prompt_path
    from ..queue.render_jobs import no_pending_job

    try:
        nothing_pending = no_pending_job(queue.getQueue() if queue is not None else ())
    except Exception:
        nothing_pending = False
    if nothing_pending:
        # The pass takes `pending` rows only, so this click would flip the page to "rendering" and end in the same
        # tick with no process (the window refuses it the same way, with a toast). Answered, not clicked: the caller
        # can put a row back with `queue:requeue`.
        report["refused"] = "nothing-pending"
        report["error"] = "no pending job: every row is finished, cancelled or failed (queue:requeue puts one back)"
        print("capture-server: start:render refused, the queue has no pending row", flush=True)
        return report

    try:
        blocking_output = overwrite_prompt_path(queue)
    except Exception as exc:
        # Never click on an answer we could not read: a refusal is recoverable, a wedged GUI thread is not.
        report["refused"] = "unreadable_queue"
        report["error"] = (f"could not check the output paths for an overwrite prompt: "
                           f"{type(exc).__name__}: {exc}")
        return report
    if blocking_output is not None:
        report = _start_refusal_payload(blocking_output, render_state=state, queue_rows=report["queue_rows"],
                                        kind="job")
        print(f"capture-server: start:render refused, {blocking_output} exists "
              f"(the button would open a modal on the GUI thread)", flush=True)
        return report
    button.click()
    report["started"] = True
    report["method"] = "startRenderButton"
    report["render_state"] = str(getattr(tab, "_render_state", state) or state)
    try:
        options = getattr(tab, "currentRenderOptions", None)
        report["output"] = str(getattr(options, "outputPath", "") or "") or None
    except Exception:
        report["output"] = None
    return report


def _guarded_step(finish, step):
    """Wrap a timer-driven step so a raise ANSWERS a named error instead of leaving the request silent.

    `dispatch` wraps the synchronous handler, but a verb that answers from a `QTimer` runs LATER, outside that try. An
    exception there is printed by Qt and the request is never answered: measured live 2026-11-27 - `render:` pressed
    the transport while the app still said "running", `pauseRender` raised AttributeError inside the slot, and the verb
    answered nothing while every later request worked (the channel was healthy; the request was orphaned).
    """
    def run(*args, **kwargs):
        try:
            return step(*args, **kwargs)
        except Exception as exc:                  # noqa: BLE001 - the answer is the point
            try:
                finish(f"{type(exc).__name__} while {getattr(step, '__name__', 'a deferred step')}: {exc}")
            except Exception:
                pass
            return None
    return run


def _start_button(window):
    """The queue's Start control, or None when this window has none (a simplified window in a test)."""
    proc = getattr(getattr(window, "page_handles", None), "proc", None)
    return getattr(proc, "startRenderButton", None)


def _click_target(window, spec: str):
    """The widget a `click:` spec names - resolved, never clicked (the same `findChild` the verb does)."""
    from PySide6.QtWidgets import QWidget

    name = (spec or "").partition("@")[0].strip()
    if not name:
        return None
    finder = getattr(window, "findChild", None)
    if not callable(finder):
        return None
    try:
        return finder(QWidget, name)
    except Exception:
        return None


def _reaches_start(window, widget) -> bool:
    """Could a click on `widget` land on the Start control - it IS the button, or one of its ancestors?

    A `click:` names a widget and a point inside it, so a container that holds the button is a press candidate that a
    point-based rule cannot exclude. Refusing the ancestor is the recoverable side of the error: a false refusal costs
    one request, a modal on the GUI thread costs every request after it.
    """
    button = _start_button(window)
    if button is None or widget is None:
        return False
    if widget is button:
        return True
    finder = getattr(widget, "findChild", None)
    namer = getattr(button, "objectName", None)
    if not callable(finder) or not callable(namer):
        return False
    name = namer()
    if not name:
        return False
    try:
        return finder(type(button), name) is button
    except Exception:
        return False


def verb_presses_start(window, verb: str) -> bool:
    """Would this verb press the render queue's Start control?

    The list is short and mechanical: `start:` (the direct path), `render:` (it presses the same control from its own
    timer) and `click:` when the named widget can reach the button. Everything else cannot start a job. A verb that is
    added later is a candidate by NAME here, not by remembering to call a guard.
    """
    text = (verb or "").strip()
    if not text:
        return False
    if text.startswith("start:"):
        action = text[len("start:"):].split("#")[0].strip() or "render"
        return action in ("render", "start")
    if text.startswith("render:"):
        return True
    if text.startswith("click:"):
        return _reaches_start(window, _click_target(window, text[len("click:"):]))
    return False


def _overwrite_required(output_path: str | None) -> OverwriteRequired:
    """A refusal in the service's typed shape, carrying the dialog's own sentence.

    One constructor for every refusal in this channel (`queue:`/`render:` and `start:`), so the wire
    fields (`refused: "overwrite"`, `error`, `output`) are read off ONE object and cannot drift.
    """
    from ..tabs.ProcessTab import OVERWRITE_QUESTION

    paths = () if output_path is None else (str(output_path),)
    return OverwriteRequired(paths=paths, message=OVERWRITE_QUESTION)


def _start_refusal_payload(output_path: str | None, *, render_state, queue_rows, kind: str) -> dict:
    """The one shape a refused Start press answers in - the dispatch gate, the deferred press and `start_render_job`."""
    required = _overwrite_required(output_path)
    return {"stamp": _stamp(), "kind": kind, "started": False, "method": None,
            "render_state": render_state, "queue_rows": queue_rows,
            "output": required.paths[0] if required.paths else None,
            "error": required.message, "refused": "overwrite"}


def start_press_refusal(window, verb: str, *, kind: str | None = None) -> dict | None:
    """THE modal gate: the answer for a verb whose press would open the overwrite question, or None to let it through.

    Why at the dispatch and not in one verb (measured 2026-11-27): the rule used to live in `start_render_job` alone,
    so `click:startRenderButton@x,y` - the most natural thing a probe writes - pressed the same button unguarded, ran
    `ProcessTab.run` synchronously, and parked the GUI thread in `confirm`; every later verb then timed out while the
    process looked alive. `render:` had the same hole. The gate is asked where EVERY verb passes, and the predicate it
    asks is the modal's own (`ProcessTab.would_ask_for_overwrite` through `overwrite_prompt_path`) - one predicate, not
    a second copy of the file test in the channel.

    It answers None when the press cannot open a question: the verb cannot press Start, the render is not idle (the
    button is then pause/resume and `run()` never runs), or no queued output exists yet. An unreadable queue is a
    refusal, because a click on an answer we could not read is the wedge this exists to prevent.
    """
    if not verb_presses_start(window, verb):
        return None
    state = _preview_render_state(window)
    if state not in (None, "idle"):
        return None
    kind = kind or ("click" if (verb or "").strip().startswith("click:") else "job")
    queue = getattr(window, "renderQueue", None)
    try:
        rows = len(queue.getQueue()) if queue is not None else None
    except Exception:
        rows = None
    # Local import: the channel is also used without a tab (harness scripts), and only this gate needs the tab's half.
    from ..tabs.ProcessTab import overwrite_prompt_path

    try:
        blocking_output = overwrite_prompt_path(queue)
    except Exception as exc:
        report = _start_refusal_payload(None, render_state=state, queue_rows=rows, kind=kind)
        report["refused"] = "unreadable_queue"
        report["error"] = (f"could not check the output paths for an overwrite prompt: "
                           f"{type(exc).__name__}: {exc}")
        print(f"capture-server: refused {verb.strip()!r}: {report['error']}", flush=True)
        return report
    if blocking_output is None:
        return None
    report = _start_refusal_payload(blocking_output, render_state=state, queue_rows=rows, kind=kind)
    print(f"capture-server: refused {verb.strip()!r}, {blocking_output} exists "
          f"(the press would open a modal on the GUI thread)", flush=True)
    return report


def add_to_queue(window) -> OverwriteRequired | None:
    """Ask the window to add the current input; answer a typed refusal, never a dialog.

    `MainWindow.addToRenderQueue` owns the output-path derivation - including the stale `_(n)` bump - so the
    channel must not copy it. The shipped window hands back the path it would have asked about (its Q0
    contract, pinned by `tests/control/test_control_queue_add_refusal.py`); a window that speaks the service's
    API (`addToRenderQueueResult`) hands back an `OverwriteRequired` directly. Both become ONE typed value here,
    which the verbs map into their wire fields (`refused: "overwrite"`, `error`, `output`) without re-deriving
    a path and without opening anything.

    A window whose add method does not take the flag (a test double, an older window) is called the old way
    and this helper answers None - the gate then relies on that window's own checks exactly as before.
    """
    typed = getattr(window, "addToRenderQueueResult", None)
    if callable(typed):
        try:
            result = typed(overwrite=False)
        except TypeError:
            result = typed()
        return result if isinstance(result, OverwriteRequired) else None
    adder = getattr(window, "addToRenderQueue", None)
    if not callable(adder):
        return None
    try:
        accepts = "ask_overwrite" in inspect.signature(adder).parameters
    except (TypeError, ValueError):
        accepts = False
    if not accepts:
        adder()
        return None
    blocking = adder(ask_overwrite=False)
    if isinstance(blocking, OverwriteRequired):
        return blocking
    if blocking is None:
        return None
    return _overwrite_required(blocking)


def queue_service(window):
    """The queue's ONE `QueueService` for this window - the page's instance, resolved once and remembered.

    The store, its view and its row source are the page's (Q1/Q2), so the service that commands them is recorded on
    the page (`processTab.queue_service`) and asked for on every verb. A window with no page (a harness script, a
    test double) keeps the same instance on the window. This is an ACCESSOR, not a constructor at the call site: a
    second instance would be a second overwrite policy over one store, and the channel must see the page's.
    """
    page = getattr(window, "processTab", None)
    owner = page if page is not None else window
    service = getattr(owner, "queue_service", None)
    if service is not None:
        return service
    from ..queue.service import QueueService
    from ..tabs.ProcessTab import OVERWRITE_QUESTION, would_ask_for_overwrite

    store = getattr(window, "renderQueue", None)
    if store is None:
        raise AttributeError("this window has no renderQueue to command")
    service = QueueService(store, exists=would_ask_for_overwrite, message=lambda: OVERWRITE_QUESTION)
    try:
        owner.queue_service = service
    except Exception:                         # pragma: no cover - a slot that refuses attributes
        pass
    return service


def queue_rows_payload(window) -> dict:
    """Q3's snapshot: the queue exactly as `QueueService.rows()` states it - no widget, no page, no row painter.

    A consumer without a window (a probe, a test, a future second process) gets the same eight numbers the table
    paints, from the store's own read path. The verb only wraps this in `_finish`; the fields are the service's
    `RowSnapshot`, so the wire shape and the snapshot cannot drift.
    """
    rows = [{"index": row.index, "input": row.input, "output": row.output, "status": row.status,
             "progress": row.progress, "error": row.error, "fps": row.fps, "eta": row.eta}
            for row in queue_service(window).rows()]
    return {"stamp": _stamp(), "kind": "queue_rows", "rows": rows}


def drain_requests(root: str, dispatch, *, state: dict | None = None, now: float | None = None,
                   grace_s: float = EMPTY_REQUEST_GRACE_S) -> int:
    """Take every readable request out of the drop box exactly once and hand it to `dispatch(verb, id)`.

    Two sources, one contract - a request either reaches `dispatch` or is answered with an error:

    * `request` (legacy single slot): the verb may carry its id as `verb#<id>`, and the text is passed verbatim
      so `handle()` keeps parsing it the way it always has;
    * `requests/<id>`: the file NAME is the id, so two clients publishing with `os.replace` never overwrite each
      other, and the content is the verb verbatim (a `#` inside it, as in `preview:<clip>#model=custom`, is the
      verb's own, not an id).

    Files are read with replacement characters (see `_read_request`), and an EMPTY file is left in place for the
    next tick: a client writing in place truncates first, and consuming that window loses the request silently.
    Past `grace_s` the empty file is a request the loop must answer - it is dispatched as the empty verb (which
    `page_request_error` rejects), then removed so it cannot answer again every tick.

    Returns the number of requests dispatched, rejections included: they were answered, not dropped.
    """
    if state is None:
        state = {}
    if now is None:
        now = time.monotonic()
    empty_since = state.setdefault("empty_since", {})

    pending: list[tuple[str, str | None, bool]] = []
    legacy_path = os.path.join(root, LEGACY_REQUEST_NAME)
    if os.path.isfile(legacy_path):
        pending.append((legacy_path, None, True))
    directory = os.path.join(root, REQUESTS_DIR_NAME)
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        names = []
    for name in names:
        if name.startswith(".") or name.endswith(".tmp"):
            # `write tmp; os.replace(tmp, final)` is the sanctioned way to publish a request: the stage is not a
            # request and must not be consumed (the client may be between the two calls).
            continue
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            pending.append((path, name, False))

    batch: list[tuple[str, str | None, bool, str]] = []
    for path, request_id, legacy in pending:
        try:
            text = _read_request(path)
        except OSError:
            # Not consumed: an unreadable file stays where its owner can see it and is retried next tick.
            continue
        batch.append((path, request_id, legacy, text))

    live = {path for path, _request_id, _legacy, _text in batch}
    for stale in [path for path in empty_since if path not in live]:
        del empty_since[stale]

    served = 0
    for path, request_id, _legacy, text in batch:
        if not text.strip():
            first = empty_since.setdefault(path, now)
            if now - first < grace_s:
                continue
            empty_since.pop(path, None)
            _discard(path)
            served += 1
            _dispatch_safely(dispatch, "", request_id, path)
            continue
        empty_since.pop(path, None)
        # Unlink BEFORE dispatch: `capture()` can run for seconds, and the legacy slot must be free for the next
        # writer - otherwise this unlink would delete the request that writer just published.
        _discard(path)
        served += 1
        _dispatch_safely(dispatch, text, request_id, path)
    return served


def wheel_spec(spec: str) -> tuple[str, tuple[int, int] | None, int, str | None]:
    """Parse `wheel:<objectName>@x,y[:<angleDelta>]` into `(target, point, delta, error)`.

    A wheel is the one gesture the control surface had no verb for, so every live check of a zoom was hand-driven through
    `xdotool click 4` at screen coordinates - unreadable in a report and unrepeatable in a different window. The answer
    carries `accepted`, which is the number that matters: the widget either consumed the notch (its `wheelEvent` ran) or
    it did not.

    `delta` is Qt's own `angleDelta().y()`: 120 per notch, the sign is the direction. No argument means one notch up.
    """
    target, _, rest = spec.partition("@")
    target = target.strip()
    if not target:
        return "", None, 120, "expected wheel:<objectName>@x,y[:delta]"
    point_text, _, delta_text = rest.partition(":")
    if "," not in point_text:
        return target, None, 120, "expected x,y after the widget name"
    try:
        x, y = (int(value) for value in point_text.split(",", 1))
    except ValueError:
        return target, None, 120, "point is not x,y"
    try:
        delta = int(delta_text) if delta_text.strip() else 120
    except ValueError:
        return target, None, 120, "delta is not an integer"
    if delta == 0:
        return target, (x, y), 0, "a zero delta is not a notch"
    return target, (x, y), delta, None


def validate_input_path(path: str) -> tuple[str | None, str | None]:
    """``(error, resolved)`` for an `input:` request - pure, so a test needs no window.

    An empty path and a path that does not exist are the two ways a probe gets this wrong (a typo, a relative path run
    from another directory); both are answered, never silently ignored.
    """
    text = (path or "").strip()
    if not text:
        return "empty path", None
    resolved = os.path.abspath(os.path.expanduser(text))
    if not os.path.isfile(resolved):
        return f"no such file: {resolved}", None
    return None, resolved


#: What one poll of a `preview:` job says. `PREVIEW_PENDING` keeps the verb waiting; every other verdict is an answer.
PREVIEW_PENDING = "pending"
PREVIEW_FINISHED = "finished"
PREVIEW_REFUSED = "refused"
PREVIEW_FAILED = "failed"

#: How long a DELIVERED click may take to produce a backend child before its absence counts as a refusal.
PREVIEW_SPAWN_GRACE_S = 5.0
#: ... and how long the app's own toast then gets to be read (`NotificationOverlay(..., timeout=1500)`).
PREVIEW_REFUSAL_GRACE_S = 0.6
#: How long a child that has EXITED may take to leave its file and the app's completion path behind it: `wait()`
#: returns in the writer thread before the last bytes are flushed and before `guiChangesOnRenderCompletion` runs.
PREVIEW_EXIT_SETTLE_S = 5.0
#: The verb's whole ceiling: a 4K preview of a long clip is minutes, a wedged job must not hold the channel for ever.
PREVIEW_TIMEOUT_S = 300.0
#: The `render:` verb's ceiling: a queue item is a FULL render, minutes to tens of minutes. The old rule allowed
#: 9000 * 100 ms = 15 min; same number, now enforced by `PreviewWatch` instead of a tick counter.
RENDER_TIMEOUT_S = 900.0
#: Exit codes `ProcessTab.guiChangesOnRenderCompletion` itself counts as a finished job (the Windows ncnn fault).
PREVIEW_OK_CODES = (0, 3221225477)


def preview_output_bytes(path: str) -> int | None:
    """The preview file's size when it is a REAL file with bytes in it - else None (missing, empty, unreadable).

    A truncate-then-grow file is the normal shape of a running render, so "exists" is never enough: a zero-byte
    `_preview.mkv` left by the app's `FileHandler().removeFile()`/an opening writer is not a finished preview. A path
    that is not a path at all (None from a queue row without an output) is the same answer, not an exception: the
    watcher runs inside a timer, where a raise ends the answer chain.
    """
    try:
        size = os.path.getsize(path)
    except (OSError, TypeError, ValueError):
        return None
    return size if size > 0 else None


def _preview_child(window):
    """The backend child: `renderProcess` lives on the ProcessTab, never on the window (see the verb's history)."""
    tab = getattr(window, "processTab", None)
    return getattr(tab, "renderProcess", None) if tab is not None else None


def _preview_render_state(window):
    """The glue's own state word (`idle`/`running`/`paused`), the app's statement that a job is in flight."""
    tab = getattr(window, "processTab", None)
    return getattr(tab, "_render_state", None) if tab is not None else None


def _preview_button_enabled(window) -> bool:
    """Whether the transport button is usable - the ONLY signal the old rule trusted, and it is always true.

    `ProcessTab.RENDER_CONTROLS` enables the transport in `idle`, `running` AND `paused` (one button carries
    play/pause/resume), so "the button looks enabled" says nothing about a job; the child does.
    """
    proc = getattr(getattr(window, "page_handles", None), "proc", None)
    button = getattr(proc, "startRenderButton", None)
    try:
        return bool(button is not None and button.isEnabled())
    except Exception:
        return False


def _preview_exit_code(child) -> int | None:
    """The child's exit code, or None while it is alive (a child that cannot be polled counts as alive)."""
    try:
        return child.poll()
    except Exception:
        return None


# --- the preview pane's whole state, in one read (plan P5) -------------------------------------------


def _preview_session(window):
    """The pane's press session if this window has one - a read, never a creation.

    Prefers the controller's session (the pane's one record); a tab wired by hand keeps its own on the page. A window
    without either is answered as "no session", not as an exception.
    """
    tab = getattr(window, "processTab", None)
    if tab is None:
        return None
    controller = getattr(tab, "_preview_controller", None)
    getter = getattr(controller, "session", None)
    session = getter() if callable(getter) else None
    if session is not None:
        return session
    return getattr(tab, "_preview_session_local", None)


def _preview_scrubber_paint(window):
    """The scrubber's own last paint record (`scrub_report()["paint"]`), or None when this pane has no scrubber.

    Read from the named widget, the same report the per-widget state answer serves, so the dump does not need a second
    copy of "what was drawn where".
    """
    finder = getattr(window, "findChild", None)
    if not callable(finder):
        return None
    try:
        from PySide6.QtWidgets import QWidget

        widget = finder(QWidget, "preview_timeline")
    except Exception:
        return None
    report = getattr(widget, "scrub_report", None)
    if not callable(report):
        return None
    try:
        return report().get("paint")
    except Exception:
        return None


def _preview_owner_answer(window):
    """The one painter decision as data (kind + its three permissions + whether a clock/surface exist), or None."""
    tab = getattr(window, "processTab", None)
    if tab is None:
        return None
    try:
        from ...preview.inputs import inputs_of
        from ...preview.owner import owner_of

        owner = owner_of(inputs_of(tab))
    except Exception:
        return None
    return {
        "kind": owner.kind.value,
        "may_paint": bool(owner.may_paint),
        "may_want": bool(owner.may_want),
        "may_seek_any": bool(owner.may_seek_any),
        "has_clock": owner.clock is not None,
        "has_surface": owner.surface is not None,
    }


def preview_mode_report(window, mode: str) -> dict:
    """The control channel's `mode:` verb, through the ONE predicate (W3.5).

    The channel used to dispatch `SET_MODE` straight to the controller, whose only gate was `phase in (IDLE, CLOSED)`:
    the bar refused a mode on a pane with no picture while `mode:sbs` changed the view state anyway. The answer keeps the
    verb's report shape and adds `refused`/the predicate's own words, so a probe can tell "the mode was already sbs"
    from "the pane refused the verb".
    """
    from ...preview.state import PreviewCommand
    from ...preview.verbs import verdict

    report = {"stamp": _stamp(), "kind": "mode", "requested": mode, "error": None, "refused": False,
              "before": None, "mode": None}
    tab = getattr(window, "processTab", None)
    controller = getattr(tab, "_preview_controller", None)
    dispatch = getattr(controller, "dispatch", None)
    if not callable(dispatch):
        report["error"] = "the window has no preview controller"
        return report
    reader = getattr(controller, "state", None)
    state = reader() if callable(reader) else None
    if state is None:
        report["error"] = "the preview controller has no state"
        return report
    report["before"] = getattr(state, "mode", None)
    answer = verdict(PreviewCommand.SET_MODE, state, mode)
    if not answer.allowed:
        report["refused"] = True
        report["error"] = f"preview: set_mode refused - {answer.why}"
        return report
    try:
        dispatch(PreviewCommand.SET_MODE, mode)
    except Exception as exc:  # pragma: no cover - a controller that refuses must answer, not drop the channel
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report
    reader = getattr(controller, "state", None)
    state = reader() if callable(reader) else state
    report["mode"] = getattr(state, "mode", None)
    return report


def toast_texts(window) -> list[str]:
    """Whatever the app is telling the user right now, as text.

    A refusal ("Video is not loaded!", "Please select at least one model!") is delivered as a toolkit toast and reaches
    nothing else - the app log stays silent, which is why a refused job looked like one that started and vanished. One
    reader for both verbs (`preview:`, `render:`), so a refusal is quoted the same way wherever it is answered from.
    """
    try:
        from ..dialogs.toolkit_dialogs import _toast_manager_for

        manager = _toast_manager_for(window)
        texts = []
        for toast in getattr(manager, "_toasts", {}).values():
            label = getattr(toast, "message_label", None)
            text = label.text() if label is not None else ""
            if text:
                texts.append(str(text))
        return texts
    except Exception:
        return []


def focus_answer(window) -> dict:
    """Which widget has the keyboard focus, and the ancestry that put it there: `focus:` verb.

    Why a verb of its own: a keyboard wave is proven by WHERE focus went, and neither a screenshot nor a grab can
    answer it - a focused button paints the same pixels as a hovered one, and `state:<name>` answers about a widget the
    caller already named (it cannot say "the one the user is on"). `chain` runs from the focus widget up to the
    window, so a walk can assert the REGION ("inside General", "inside the deck") without knowing every row's name.

    `window_active` is recorded separately on purpose: on a leased Xvfb instance with no window manager the top-level
    is often inactive while the app's own focus widget is perfectly real, so `hasFocus()` False must not be read as
    "no focus" (2026-12-04).
    """
    from PySide6.QtWidgets import QApplication, QWidget

    target = QApplication.focusWidget()
    report = {"stamp": _stamp(), "kind": "focus", "error": None, "focus": None,
              "window_active": bool(window.isActiveWindow()) if window is not None else None}
    if target is None:
        report["error"] = "no focus widget"
        return report
    chain: list[dict] = []
    node: QWidget | None = target
    seen = 0
    while node is not None and seen < 8:
        chain.append({"class": type(node).__name__, "name": node.objectName() or "",
                      "visible": bool(node.isVisible()), "enabled": bool(node.isEnabled()),
                      "focus_policy": int(node.focusPolicy())})
        if node is window:
            break
        node = node.parentWidget()
        seen += 1
    origin = target.mapToGlobal(target.rect().topLeft())
    report["focus"] = {
        "class": type(target).__name__,
        "name": target.objectName() or "",
        # Where the focus IS on the screen: "Right off the rail lands on the row nearest the button" is a claim about a
        # Y, and the name alone cannot make it (a row's leaf may be anonymous).
        "global": [origin.x(), origin.y(), target.width(), target.height()],
        "text": getattr(target, "text", None)() if callable(getattr(target, "text", None)) else None,
        "visible": bool(target.isVisible()),
        "enabled": bool(target.isEnabled()),
        "in_window": bool(window is not None and (target is window or window.isAncestorOf(target))),
        "chain": chain,
    }
    return report


def preview_state_answer(window) -> dict:
    """The whole preview state in ONE answer: `{snapshot, ticket, epoch, paint, owner}` (plan P5).

    Why one answer: the pane is described by four things that lived in four places - the state's numbers (in the bar's
    widgets), the press record (in the session), what the scrubber painted (in this widget's report) and who owns the
    pane (a page predicate). Read separately they describe four instants, which is exactly how "the band says 20.6 s
    while the picture is at 8.9 s" becomes an argument.

    `snapshot` is the session's `dump()["snapshot"]` (epoch/ticket facts plus the state numbers the page feeds);
    `ticket` the press record's detail; `epoch` the sweep generation; `paint` the scrubber's last rects; `owner` the
    kind and its flags. A page without a preview session answers the five keys as None with an `error` line - a
    documented answer, not an exception. Nothing here writes: the verb is a READ of the pane.
    """
    report = {"stamp": _stamp(), "kind": "preview", "error": None,
              "snapshot": None, "ticket": None, "epoch": None, "paint": None, "owner": None}
    tab = getattr(window, "processTab", None)
    if tab is None:
        report["error"] = "no process tab"
        return report
    session = _preview_session(window)
    if session is None:
        report["error"] = "no preview session on this page"
        return report
    dump = getattr(session, "dump", None)
    if not callable(dump):
        report["error"] = "the preview session has no dump()"
        return report
    try:
        answer = dump() or {}
    except Exception as exc:  # a broken dump is a fact about the pane, not a broken channel
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report
    for key in ("snapshot", "ticket", "epoch", "paint", "owner"):
        report[key] = answer.get(key)
    if report["paint"] is None:
        report["paint"] = _preview_scrubber_paint(window)
    if report["owner"] is None:
        report["owner"] = _preview_owner_answer(window)
    return report


@dataclass
class PreviewWatch:
    """The completion rule of a render JOB: the BACKEND CHILD's exit, never the button's look.

    Why this is a class and not a closure: the rule it replaces answered `finished: true` in ~1.2 s while the render
    ran 18-20 s and wrote 493 frames (measured three times on 2026-11-25). The transport button is enabled in every
    state, so `wait_finish` concluded "the job is over" before the backend child even existed. Three things make
    that impossible now:

    * `finished` needs a child we did NOT see before the press (a `renderProcess` left over from an earlier job is
      not this job's child), the child EXITED, and either its file holds bytes or the app's completion path ran;
    * a child that is alive keeps the verb pending however the button looks;
    * a refusal is the app's own answer: no child ever appeared, the glue stayed `idle` and the button stayed
      enabled - wait out the spawn and toast windows, then answer with the toast text (never with `finished`).

    Two verbs apply it and only one rule exists: `preview:` (over `TEMP_DOWNLOAD_PATH/<clip>_preview.mkv`) and
    `render:` (over the queue item's own output path) - the second had the same defect and its own copy of the button
    rule until 2026-11-27. `what` only names the job in the sentences a failed verdict carries.

    Pure on purpose: `tick()` reads a window-like object and the real file, so a fake window/process/button proves
    the rule offscreen (``tests/control/test_control_preview_verb.py``,
    ``tests/control/test_control_verbs_invariants.py``) and the verbs apply exactly that rule.
    """

    output_path: str
    #: `time.monotonic()` at the press - the clock of every comparison in `tick()` (never the wall clock).
    started_at: float
    previous_child: object | None = None
    spawn_grace_s: float = PREVIEW_SPAWN_GRACE_S
    refusal_grace_s: float = PREVIEW_REFUSAL_GRACE_S
    exit_settle_s: float = PREVIEW_EXIT_SETTLE_S
    timeout_s: float = PREVIEW_TIMEOUT_S
    #: "preview" or "render" - the job's name in the reason text, nothing else reads it.
    what: str = "preview"
    seen_child: bool = False
    exited_at: float | None = None

    def tick(self, window, *, now: float | None = None) -> tuple[str, str | None]:
        """One poll: ``(verdict, reason)``; the reason is filled only for ``PREVIEW_FAILED``."""
        now = time.monotonic() if now is None else now
        elapsed = now - self.started_at
        child = _preview_child(window)
        state = _preview_render_state(window)
        fresh = child is not None and child is not self.previous_child
        if fresh:
            self.seen_child = True

        if fresh:
            code = _preview_exit_code(child)
            if code is None:
                # The backend exists and is alive: this is a render in progress, whatever the button says.
                return PREVIEW_PENDING, None
            self.exited_at = self.exited_at if self.exited_at is not None else now
            size = preview_output_bytes(self.output_path)
            # `idle` after a child existed is `guiChangesOnRenderCompletion` having run (the glue is `running` from
            # the press, synchronously, before the writer thread spawns the child).
            completed = state == "idle"
            if size is not None or completed:
                if code not in PREVIEW_OK_CODES:
                    return PREVIEW_FAILED, (f"the backend exited with code {code} before the {self.what} finished "
                                            f"(the {self.what} file holds {size or 0} bytes)")
                if size is None and not completed:
                    return PREVIEW_FAILED, f"the backend exited cleanly but wrote no {self.what} file"
                return PREVIEW_FINISHED, None
            # Exited, but neither the file nor the app's completion has landed yet: the last bytes are flushed and
            # the hand-over runs after `wait()`, so give them a bounded settle window instead of a verdict now.
            if now - self.exited_at >= self.exit_settle_s:
                return PREVIEW_FAILED, (f"the backend exited with code {code} and left no {self.what} file at "
                                        f"{self.output_path}")
            return PREVIEW_PENDING, None

        if not self.seen_child and elapsed >= self.spawn_grace_s + self.refusal_grace_s:
            # No child ever appeared. The click only "did nothing" when the app refused it - and a refusal is
            # answered by the app's own toast, so wait that window out and let the verb read the text.
            if _preview_button_enabled(window) and state in (None, "idle"):
                return PREVIEW_REFUSED, None

        if elapsed >= self.timeout_s:
            return PREVIEW_FAILED, f"timeout waiting for the {self.what} render to finish"
        return PREVIEW_PENDING, None


def install(window) -> None:
    """Arm the server on ``window``. Never returns anything; the app keeps running."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from ..devtools import layout_dump
    from ..devtools import page_capture

    channel = mode()
    root = channel.directory or control_root()
    os.makedirs(root, exist_ok=True)
    delay = int(os.environ.get("RVE_UI_CAPTURE_DELAY_MS", "40000"))
    step = int(os.environ.get("RVE_UI_CAPTURE_STEP_MS", "120"))
    steps = page_capture.steps(window)
    if not steps:
        print("capture-server: the window has no pages to walk", flush=True)
        return
    by_name = {name: action for name, action in steps}
    ready_path = os.path.join(root, "ready")
    request_path = os.path.join(root, "request")
    done_path = os.path.join(root, "done")
    for path in (ready_path, done_path, request_path):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    # The warm-up walk exists for measurement runs (every page touched once so the first grab is settled). The bare
    # `=1` channel must NOT walk: it would switch pages under the user's hands. It polls immediately and only warms
    # a page when a request asks for it. The mode decides - never the raw environment again (an empty-but-exported
    # value used to land here as "explicit directory", `Mode` in one place).
    always_on = not channel.walk
    #: `dispatching` is the stack of request ids whose handlers are running: an answer written from inside a handler
    #: binds to the request at the top, never to "the latest request" (`_answering_id`).
    state = {"warming": not always_on, "index": 0, "walk_before": None, "empty_since": {}, "dispatching": []}

    if always_on:
        with open(ready_path, "w", encoding="utf-8") as ready_file:
            ready_file.write(_stamp())
        print(f"control channel: ready (no warm-up walk) in {root}", flush=True)

    def warm(index: int) -> None:
        if index == 0:
            # The walk is an INSTRUMENT, not a user: remember where the interface is before step 0, so finishing the
            # walk does not leave the window on the last page's last tab. On a fresh boot that leftover was the empty
            # Logs tab of the settings-nested host, and every probe that waited for `ready` photographed it (measured
            # 2026-11-24: `state:processSettingsContainer -> currentIndex: 4`, `state:tabWidget -> currentIndex: 2`;
            # one click on any tab fixed the view).
            state["walk_before"] = page_capture.walk_state(window)
        if index >= len(steps):
            # Restore BEFORE `ready` is written: a client that waits for the file must never observe a half-walked
            # interface. A capture ON REQUEST keeps its own behaviour (it ends on the last requested stem).
            before = state.pop("walk_before", None)
            page_capture.restore_walk_state(window, before)
            QApplication.processEvents()
            state["warming"] = False
            with open(ready_path, "w", encoding="utf-8") as ready_file:
                ready_file.write(_stamp())
            print(f"capture-server: ready ({len(steps)} pages) in {root}", flush=True)
            print(f"capture-server: walk restored to page {before.get('page') if before else None}", flush=True)
            QTimer.singleShot(0, poll)
            return
        _name, action = steps[index]
        action()
        QApplication.processEvents()
        QTimer.singleShot(step, lambda: warm(index + 1))

    def dispatch(wanted: str, request_id: str | None = None) -> None:
        """Dispatch ONE drained request: the modal gate first, then its handler with its id bound for the answers.

        The id is pushed for the whole time the handler runs, so every synchronous `_finish` binds to THIS request
        (`_answering_id`) - including one written after the handler pumped the event loop and another request was
        dispatched inside it. A verb that answers from a timer carries the id itself (see `queue`/`render`/`preview`/
        `capture`), because no handler is on the stack when its timer fires.
        """
        wanted, request_id = split_request_verb(wanted, request_id)
        state["dispatching"].append(request_id)
        try:
            refusal = start_press_refusal(window, wanted)
            if refusal is not None:
                refusal["request_id"] = request_id
                _finish(refusal)
                return
            handle(wanted, request_id)
        except Exception as exc:
            # This loop IS the channel, and a handler that raises also skips the reschedule below: one bad verb
            # then silences every later request (measured 2026-11-23). Answer the error, keep polling. The id is
            # explicit because a handler may have raised before it bound its own answer.
            print(f"capture-server: {wanted!r} failed: {type(exc).__name__}: {exc}", flush=True)
            try:
                _finish({"stamp": _stamp(), "kind": "error", "request_id": request_id,
                         "error": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
        finally:
            state["dispatching"].pop()

    def poll() -> None:
        if os.path.exists(os.path.join(root, "quit")):
            print("capture-server: quit requested", flush=True)
            QApplication.quit()
            return
        if state["warming"]:
            QTimer.singleShot(120, poll)
            return
        try:
            # Both sources: the legacy `request` slot and one file per request under `requests/<id>`. Reading
            # with replacement characters, keeping an empty file for the next tick and answering an unknown verb
            # all live in `drain_requests` - the reasons are there and in the tests.
            drain_requests(root, dispatch, state=state)
        except Exception as exc:
            # The reschedule BELOW is the channel, so it runs whatever the intake did: one request that surprises
            # the reader must cost that request, never every later one (measured 2026-11-24: a `UnicodeDecodeError`
            # inside the old read left the app answering nothing at all).
            print(f"capture-server: request intake failed: {type(exc).__name__}: {exc}", flush=True)
        QTimer.singleShot(120, poll)

    if always_on:
        QTimer.singleShot(0, poll)

    def probe(spec: str) -> None:
        """Name the painter at a point: `probe:<objectName>@<window_x>,<window_y>`.

        The point is in WINDOW coordinates and is mapped into the widget here, because a widget's live origin cannot be
        reproduced offscreen (measured: `generalSettings` is 480x539 and a window point that looks "inside" maps outside
        it in a differently sized build). The answer is `childAt`'s chain - the only form that names a painter, since a
        custom `paintEvent` widget carries no fill attribute to query - plus each step's own pixel.
        """
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import QWidget

        target, _, coords = spec.partition("@")
        target = target.strip()
        root_widget = window.findChild(QWidget, target)
        report = {"stamp": _stamp(), "kind": "probe", "target": target, "point": coords.strip() or None,
                  "error": None, "chain": []}
        if root_widget is None:
            report["error"] = "widget not found"
            _finish(report)
            return
        if not coords.strip():
            report["error"] = "no point given (expected name@x,y in window coordinates)"
            _finish(report)
            return
        try:
            wx, wy = (int(v) for v in coords.split(","))
        except ValueError:
            report["error"] = "point is not x,y"
            _finish(report)
            return
        node = root_widget
        local = root_widget.mapFrom(window, QPoint(wx, wy))
        report["local_point"] = [local.x(), local.y()]
        report["target_size"] = [root_widget.width(), root_widget.height()]
        point = local
        while True:
            child = node.childAt(point.x(), point.y())
            if child is None:
                break
            step = child.mapFrom(node, point)
            image = child.grab().toImage()
            pixel = None
            if 0 <= step.x() < image.width() and 0 <= step.y() < image.height():
                pixel = list(image.pixelColor(step.x(), step.y()).getRgb())
            report["chain"].append({"class": type(child).__name__, "name": child.objectName(),
                                    "geometry": [child.x(), child.y(), child.width(), child.height()],
                                    "local": [step.x(), step.y()], "pixel": pixel})
            node = child
            point = step
        _finish(report)
        print(f"capture-server: probe {target}@({wx},{wy}) -> {len(report['chain'])} step(s)", flush=True)

    def tab(spec: str) -> None:
        """Select an inner tab by name or index: `tab:<objectName>@<index|label>`.

        The process page's tabs (General / Encoder Options / Render Queue / ...) are a toolkit `TopTabHost` inside the
        page, not the outer nav stack - `page:` cannot reach them, and clicking a strip whose tab widths depend on the
        theme and the label text is a guess that reads as "the click did nothing" (the same failure the old
        `click:processSettingsContainer@25,25` workaround existed for). This answers with the index and the text so a
        probe can prove WHICH tab it got.
        """
        from PySide6.QtWidgets import QWidget

        target, _, which = spec.partition("@")
        host = window.findChild(QWidget, target.strip())
        report = {"stamp": _stamp(), "kind": "tab", "target": target.strip(), "requested": which.strip(),
                  "error": None, "index": None, "text": None}
        if host is None or not hasattr(host, "setCurrentIndex"):
            report["error"] = "widget not found" if host is None else "not a tab host"
            _finish(report)
            return
        index = None
        if which.strip().isdigit():
            index = int(which.strip())
        else:
            try:
                for candidate in range(host.count()):
                    if host.tabText(candidate).strip().lower() == which.strip().lower():
                        index = candidate
                        break
            except Exception as exc:
                report["error"] = f"{type(exc).__name__}: {exc}"
        if index is None or not 0 <= index < host.count():
            report["error"] = f"no tab {which.strip()!r} on {target.strip()} ({host.count()} tabs)"
            _finish(report)
            return
        host.setCurrentIndex(index)
        for _ in range(4):
            QApplication.processEvents()
        report["index"] = int(host.currentIndex())
        try:
            report["text"] = host.tabText(report["index"])
        except Exception:
            report["text"] = None
        _finish(report)
        print(f"capture-server: tab {target.strip()} -> {report['index']} ({report['text']!r})", flush=True)

    def scale(spec: str) -> None:
        """Set the toolkit's process-wide UI scale: `scale:1.5`.

        The scale is one factor for the whole window (`UiScale`), so judging it needs the SAME window before and
        after - which a re-run with a different environment cannot give. The answer echoes the factor actually in
        force (the toolkit clamps to its own range) and the resolved application-font pixel size, so a probe can
        tell "the number moved" from "the number moved and the text followed"; page overflow is judged by the
        existing `audit:` verb right after.
        """
        from PySide6.QtWidgets import QApplication

        from sli_ui_toolkit.managers import UiScale

        report = {"stamp": _stamp(), "kind": "scale", "requested": spec.strip(), "error": None}
        manager = UiScale.get_instance()
        try:
            requested = float(spec.strip())
        except ValueError:
            report["error"] = f"not a number: {spec.strip()!r}"
            _finish(report)
            return
        report["before"] = float(manager.factor())
        manager.set_factor(requested)
        for _ in range(6):
            QApplication.processEvents()
        report["factor"] = float(manager.factor())
        # Qt reports exactly one of the two (-1 for the unused channel): the app face is a POINT size on this host.
        font = QApplication.font()
        report["applicationFontPx"] = int(font.pixelSize())
        report["applicationFontPt"] = round(float(font.pointSizeF()), 2)
        _finish(report)
        print(f"capture-server: scale {requested} -> {report['factor']}", flush=True)

    def set_view_mode(spec: str) -> None:
        """Switch the preview's compare mode without the toolbar: `mode:single|sbs|split`.

        The toolbar's three buttons are the app's own path, but a synthetic click on that toolbar does not always
        arrive: measured 2026-12-04 on a 1990x1060 window, `click:preview_mode_sbs@10,10` produced no `set_mode` line
        at all, so a compare-mode A/B could not be run. The verb dispatches the SAME `PreviewCommand.SET_MODE` those
        buttons emit, through the pane's controller - and since W3.5 it asks the same `can_run` predicate first
        (`preview_mode_report`), so the channel cannot change a view the bar would refuse.
        """
        from PySide6.QtWidgets import QApplication

        report = preview_mode_report(window, spec.strip())
        if report.get("error") is None:
            for _ in range(4):
                QApplication.processEvents()
        _finish(report)
        print(f"capture-server: mode {spec!r} -> {report.get('mode') or report.get('error')}", flush=True)

    def load_input(path: str) -> None:
        """Set the process page's input file the way the file dialog does, without the dialog: `input:<path>`.

        The dialog's last step is `MainWindow.loadVideo(inputFile)`; the input field, the probe, the queue add and the
        Render Preview button's enablement all hang off that call. Without this verb a live probe cannot reach any of
        it: measured 2026-11-24, `render:` and `preview:` answer NOTHING at all - no payload, no error, no log line -
        while no input file is set, which reads exactly like a dead channel.

        The answer reports what the APP ended up with, not what was asked: `loadVideo` refuses a file it cannot probe
        and leaves the field empty, so the verb says so instead of pretending success.
        """
        report = {"stamp": _stamp(), "kind": "input", "requested": path, "error": None, "loaded": None}
        error, resolved = validate_input_path(path)
        if error:
            report["error"] = error
            _finish(report)
            print(f"capture-server: input {path!r} -> {error}", flush=True)
            return
        loader = getattr(window, "loadVideo", None)
        if loader is None:
            report["error"] = "the window has no loadVideo"
            _finish(report)
            return
        loader(resolved)
        for _ in range(8):
            QApplication.processEvents()
        field = getattr(getattr(window.page_handles, "general", None), "inputFileText", None)
        shown = field.text().strip() if field is not None and hasattr(field, "text") else None
        report["loaded"] = shown or None
        if not shown:
            report["error"] = "the app did not take the file (its probe rejected it); the input field is empty"
        _finish(report)
        print(f"capture-server: input {resolved} -> loaded={report['loaded']!r} error={report['error']!r}", flush=True)

    def hover(spec: str) -> None:
        """Put a widget's HOVER state there, two ways.

        * `hover:<objectName>@x,y` - a toolkit `Button`'s own picker: the answer names the REGION the pointer would light.
        * `hover:<objectName>` / `hover:<objectName>@out` - a PLAIN widget: a real `QEnterEvent` / `Leave` to it, with the
          pointer moved along. This is how a hover rule on anything that is not a Button (the deck card's rail control,
          which only appears while its card is hovered) is observed live at all.

        Why this verb exists: the leased Xvfb delivers NO pointer MOTION to the app window. Measured 2026-12-02 on a
        leased instance: `xdotool mousemove` over the queue row's "..." region and over a ribbon cell moved not one
        pixel, while an `xdotool click 1` on an inner tab DID switch it - button events arrive, motion does not. Without
        this verb a hover rule (what paints under the pointer, what must not) cannot be observed live at all, and a
        capture that shows nothing reads as "the hover does not work".

        The call is the toolkit's own entry, `Button._update_hover_region(point)` - the one `mouseMoveEvent` and
        `enterEvent` both funnel into, and the one the offscreen ribbon test drives. This is the app's answer for that
        point, not a second hover implementation: the answer carries the region the pointer would light, so a probe can
        prove the point LANDED where it meant to before reading the pixels.
        """
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtWidgets import QApplication, QWidget

        target, _, coords = spec.partition("@")
        target = target.strip()
        if not coords.strip() or coords.strip().lower() in ("out", "leave"):
            # A plain WIDGET's hover, the way Qt delivers it: `hover:<objectName>` sends Enter, `hover:<objectName>@out`
            # sends Leave. `xdotool mousemove` moves nothing on this display (measured 2026-12-02: not one pixel over
            # the queue row's "..." or a ribbon cell, while `xdotool click 1` DOES arrive), so a hover rule on a widget
            # that is not a toolkit Button - the deck card's rail control, which appears on hover - has no other live
            # proof. The Button branch below stays what it was: it answers the REGION a pointer would light.
            matches = window.findChildren(QWidget, target)
            widget = next((candidate for candidate in matches if candidate.isVisible()),
                          matches[0] if matches else None)
            report = {"stamp": _stamp(), "kind": "hover", "target": target,
                      "entered": coords.strip().lower() not in ("out", "leave"), "error": None}
            if widget is None:
                report["error"] = "widget not found"
                _finish(report)
                print(f"capture-server: hover {target!r} -> widget not found", flush=True)
                return
            from PySide6.QtCore import QPoint
            from PySide6.QtGui import QEnterEvent, QCursor
            centre = QPoint(widget.width() // 2, widget.height() // 2)
            if report["entered"]:
                # A real `QEnterEvent` (Qt refuses a bare QEvent here: `enterEvent` is typed for it), and the pointer
                # is WARPED to the widget - a widget that asks the cursor where the pointer is (a hover rule that must
                # survive its own child control) would otherwise see the old position and un-hover itself.
                QCursor.setPos(widget.mapToGlobal(centre))
                event = QEnterEvent(centre.toPointF(), centre.toPointF(),
                                    QPointF(widget.mapToGlobal(centre)))
                QApplication.sendEvent(widget, event)
            else:
                # `@out` means the POINTER LEFT: move it outside the widget's box first, or a widget that asks the cursor
                # (the deck card keeps its hover while the pointer is inside it, see its `leaveEvent`) would answer
                # "still here" to a request that says the opposite.
                QCursor.setPos(widget.mapToGlobal(QPoint(widget.width() + 24, widget.height() + 24)))
                QApplication.sendEvent(widget, QEvent(QEvent.Type.Leave))
            for _ in range(3):
                QApplication.processEvents()
            report.update({"class": type(widget).__name__, "visible": bool(widget.isVisible()),
                           "target_size": [widget.width(), widget.height()]})
            _finish(report)
            print(f"capture-server: hover {target!r} -> {'enter' if report['entered'] else 'leave'}", flush=True)
            return
        # A name can legitimately exist twice in a stacked page: the queue's `queueRow0` is built by the TAB's table
        # and by the pane card's table from the same class. Prefer the VISIBLE one - hovering the hidden copy would
        # answer a region and paint nothing, the exact false negative this verb exists to remove.
        matches = window.findChildren(QWidget, target)
        widget = next((candidate for candidate in matches if candidate.isVisible()), matches[0] if matches else None)
        report = {"stamp": _stamp(), "kind": "hover", "target": target, "point": coords.strip() or None,
                  "error": None, "hovered_region": None, "class": None, "target_size": None,
                  "matches": len(matches), "parent_name": None}
        if widget is None:
            report["error"] = "widget not found"
            _finish(report)
            print(f"capture-server: hover {target!r} -> widget not found", flush=True)
            return
        try:
            x, y = (int(value) for value in coords.split(","))
        except ValueError:
            report["error"] = "point is not x,y"
            _finish(report)
            return
        picker = getattr(widget, "_update_hover_region", None)
        if not callable(picker):
            report["error"] = f"{type(widget).__name__} has no hover picker (not a toolkit Button)"
            _finish(report)
            return
        report["class"] = type(widget).__name__
        report["target_size"] = [widget.width(), widget.height()]
        ancestor = widget.parent()
        while ancestor is not None and not ancestor.objectName():
            ancestor = ancestor.parent()
        report["parent_name"] = ancestor.objectName() if ancestor is not None else None
        try:
            setter = getattr(widget, "setHoverActive", None)
            if callable(setter):
                setter(True)
            picker(QPointF(float(x), float(y)))
            for _ in range(4):
                QApplication.processEvents()
            report["hovered_region"] = getattr(widget, "_hovered_region", None)
        except Exception as exc:  # pragma: no cover - a widget that refuses the call
            report["error"] = f"{type(exc).__name__}: {exc}"
        _finish(report)
        print(f"capture-server: hover {target!r} at {x},{y} -> region={report['hovered_region']}", flush=True)

    def inventory(prefix: str) -> None:
        """Every interactive control the window holds: `inventory:<objectName-prefix>` (empty = all of them).

        The question a probe actually asks is "which control do I press", and the answer must not be a coordinate read
        off a screenshot: each row carries the objectName, the class, the label/checked state and the centre in WINDOW
        coordinates, so `click:<name>` can be written without guessing. Only visible controls are listed - a hidden
        duplicate (the queue's row class is built by two hosts, one of them off-screen) would otherwise answer for the
        one on screen, which is the trap `click` already documents.
        """
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractSlider, QComboBox,
                                       QLineEdit, QWidget)

        kinds = (QAbstractButton, QComboBox, QLineEdit, QAbstractSlider, QAbstractItemView)
        rows = []
        for widget in window.findChildren(QWidget):
            name = widget.objectName()
            if prefix and not name.startswith(prefix):
                continue
            # ANY named widget is listed, not only Qt's own control classes: the toolkit's CheckBox/Button are
            # `QWidget` subclasses of their own, so a filter on QAbstractButton answered "0 controls" for a page full
            # of them (measured 2026-12-08, `inventory:frameReuse` empty while `grab:@frameReuse` found it).
            if not name and not isinstance(widget, kinds):
                continue
            # HIDDEN CONTROLS ARE LISTED, with `visible: false`. The window boots on the Home page, so an inventory
            # that dropped everything invisible answered `count: 0` for a window full of settings controls (measured
            # 2026-12-08) - the names are exactly what a probe needs to navigate to the page they live on.
            try:
                top_left = widget.mapTo(window, QPoint(0, 0))
            except Exception:
                continue
            # `isVisibleTo(window)` is the question a probe asks ("would this be on screen if the window were
            # shown"): the harness hides the window while it walks the pages, so plain `isVisible()` answered False
            # for every control in a perfectly built page (measured 2026-12-08, `visible now: 0` over 76 entries).
            entry = {"name": name, "class": type(widget).__name__, "enabled": bool(widget.isEnabled()),
                     "visible": bool(widget.isVisibleTo(window) if window is not None else widget.isVisible()),
                     "shown": bool(widget.isVisible()),
                     "x": top_left.x(), "y": top_left.y(),
                     "w": widget.width(), "h": widget.height(),
                     "cx": top_left.x() + widget.width() // 2, "cy": top_left.y() + widget.height() // 2}
            text = getattr(widget, "text", None)
            if callable(text):
                try:
                    entry["text"] = str(text())[:80]
                except Exception:
                    pass
            elif isinstance(widget, QComboBox):
                try:
                    entry["text"] = widget.currentText()[:80]
                except Exception:
                    pass
            checked = getattr(widget, "isChecked", None)
            if callable(checked):
                try:
                    entry["checked"] = bool(checked())
                except Exception:
                    pass
            rows.append(entry)
        rows.sort(key=lambda row: (row["y"], row["x"]))
        _finish({"stamp": _stamp(), "kind": "inventory", "window": [window.width(), window.height()],
                 "window_visible": bool(window.isVisible()), "count": len(rows), "controls": rows})
        print(f"capture-server: inventory {prefix!r} -> {len(rows)} control(s)", flush=True)

    def scroll_to(name: str) -> None:
        """Bring a NAMED control into view: `scrollto:<objectName>`.

        `inventory:` can name a control that sits below the fold of a scrolling form, and then `click:<name>` presses a
        point outside the window and nothing happens (measured 2026-12-08: `frameReuse` at y=1105 in a 900 px window,
        `wheel:` accepted by the scroll area and the control still out of sight). This walks up to the nearest
        `QAbstractScrollArea`, scrolls so the widget's own rectangle is inside the viewport, and answers the position it
        ended at, so a probe can prove the control is now pressable instead of assuming it.
        """
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import QAbstractScrollArea, QWidget

        matches = window.findChildren(QWidget, name)
        report = {"stamp": _stamp(), "kind": "scrollto", "target": name, "found": len(matches), "error": None,
                  "instance": None, "now_in_view": False, "tried": []}
        if not matches:
            report["error"] = "widget not found"
            _finish(report)
            return
        # EVERY instance of the name is tried, in order: an app that grew from one settings page to two keeps both
        # widgets under the same objectName, and scrolling the hidden twin moved a form nobody was looking at
        # (measured 2026-12-08: `value 233`, `now_in_view false`, the control sitting at y=1922 in a 900 px window).
        for index, widget in enumerate(matches):
            ancestor = widget.parentWidget()
            area = None
            while ancestor is not None:
                if isinstance(ancestor, QAbstractScrollArea):
                    area = ancestor
                    break
                ancestor = ancestor.parentWidget()
            if area is None:
                report["tried"].append({"instance": index, "scroll_area": None, "in_view": widget.isVisible()})
                continue
            viewport = area.viewport()
            top = widget.mapTo(viewport, QPoint(0, 0)).y()
            bar = area.verticalScrollBar()
            target_value = bar.value() + top - max(0, (viewport.height() - widget.height()) // 3)
            bar.setValue(max(bar.minimum(), min(bar.maximum(), target_value)))
            QApplication.processEvents()
            in_view = bool(widget.isVisible())
            report["tried"].append({"instance": index, "scroll_area": area.objectName(), "value": bar.value(),
                                    "in_view": in_view})
            if in_view:
                report["instance"] = index
                report["now_in_view"] = True
                report["scroll_area"] = area.objectName()
                report["value"] = bar.value()
                break
        if not report["now_in_view"]:
            report["error"] = "no instance came into view"
        _finish(report)
        print(f"capture-server: scrollto {name!r} -> instance={report['instance']} in_view={report['now_in_view']}",
              flush=True)

    def windows_probe() -> None:
        """Every top-level window, and which one is actually on screen: `windows:`.

        `isVisible()` on the window this server was handed read False while the app was running fine, and a hidden window
        receives no mouse events (`delivered: []`, measured 2026-12-08). The list says whether the handed window is the
        shown one or whether a second top-level (a rebuilt shell, a dialog host) is.
        """
        from PySide6.QtWidgets import QApplication

        rows = []
        for widget in QApplication.topLevelWidgets():
            try:
                rows.append({"class": type(widget).__name__, "name": widget.objectName(),
                             "visible": bool(widget.isVisible()), "title": widget.windowTitle()[:60],
                             "size": [widget.width(), widget.height()],
                             "is_the_one": widget is window})
            except RuntimeError:
                continue
        _finish({"stamp": _stamp(), "kind": "windows", "handed_visible": bool(window.isVisible()),
                 "count": len(rows), "windows": rows})
        print(f"capture-server: windows -> {len(rows)} top-level(s), handed visible={window.isVisible()}", flush=True)

    def show_window() -> bool:
        """Make sure the window is on screen before a verb presses something.

        The harness hides the window while it walks the pages, and a HIDDEN window receives no mouse events at all: every
        press answered `delivered: []` while the widget's own state said visible-to-window (measured 2026-12-08). A verb
        that presses is an explicit act, so it shows the window first and says whether it had to.
        """
        was = bool(window.isVisible())
        if not was:
            # `show()` alone did not take on this host (isVisible stayed False), so the whole trio a window manager
            # would do is asked for, and the answer says what happened instead of assuming.
            for call in ("showNormal", "raise_", "activateWindow", "show"):
                method = getattr(window, call, None)
                if callable(method):
                    try:
                        method()
                    except Exception:
                        pass
            for _ in range(6):
                QApplication.processEvents()
        return was

    def toggle(name: str) -> None:
        """Flip a named switch: `toggle:<objectName>`.

        A checkbox whose card is hidden behind a stage switch cannot be reached with a press (measured 2026-12-08: the
        Reuse card lives in the Upscale stage panel, which is shown only while the stage's own `upscaleCheckBox` - itself
        inside the same hidden tile - says so). The state is what a test cares about, so this sets it through the widget's
        own API and answers before/after, which also makes the press-versus-state distinction visible at the call site.
        """
        show_window()
        from PySide6.QtWidgets import QWidget

        matches = window.findChildren(QWidget, name)
        report = {"stamp": _stamp(), "kind": "toggle", "target": name, "found": len(matches), "error": None}
        if not matches:
            report["error"] = "widget not found"
            _finish(report)
            return
        widget = next((candidate for candidate in matches if candidate.isVisibleTo(window)), matches[0])
        checked = getattr(widget, "isChecked", None)
        box_set = getattr(widget, "setChecked", None)
        if not callable(checked) or not callable(box_set):
            report["error"] = "not a checkable control"
            _finish(report)
            return
        report["before"] = bool(checked())
        # `setChecked` is Qt's own setter; the toolkit's CheckBox SHADOWS `stateChanged` with its own signal and funnels
        # every announced change through `_apply_check_state`, which a plain `setChecked` does not pass (measured
        # 2026-12-08: `toggle:frameReuse` flipped the widget, `settings.txt` did not move and the child gate never ran -
        # the handler was connected to the toolkit signal, which never fired). `setCheckState` is the path that funnels.
        state_set = getattr(widget, "setCheckState", None)
        new_state = not report["before"]
        if callable(state_set):
            from PySide6.QtCore import Qt

            state_set(Qt.CheckState.Checked if new_state else Qt.CheckState.Unchecked)
        else:
            box_set(new_state)
        QApplication.processEvents()
        report["after"] = bool(checked())
        report["instance"] = matches.index(widget)
        _finish(report)
        print(f"capture-server: toggle {name!r} {report['before']} -> {report['after']}", flush=True)

    def click(spec: str) -> None:
        """Send a real left click: `click:<objectName>@x,y`.

        A screenshot cannot tell "the row was selected" from "the row was clicked and nothing happened", and the
        offscreen tests deliver their own events - this routes the click the way the platform does, through the widget
        the hit-test finds.
        """
        show_window()
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtGui import QCursor
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QWidget

        # `click:<name>#right` presses the RIGHT button: the row menu is opened by it, and a probe that can only press
        # the left one cannot photograph the menu the multi-select defect is about (measured 2026-12-08).
        right = spec.strip().endswith("#right")
        if right:
            spec = spec.strip()[: -len("#right")]
        target, _, coords = spec.partition("@")
        target = target.strip()
        # Prefer the VISIBLE match: the queue's `queueRow0` is built by the tab's table and by the pane card's table from
        # one class, and the hidden copy sits off-screen (its mapped point read "Mouse event at 362, 1152 occurs outside
        # target window (1400x1000)" - measured 2026-12-02, a click that could never land).
        matches = window.findChildren(QWidget, target)
        widget = next((candidate for candidate in matches if candidate.isVisible()), matches[0] if matches else None)
        report = {"stamp": _stamp(), "kind": "click", "target": target, "point": coords.strip() or None,
                  "error": None, "hit": None, "matches": len(matches),
                  # A press on a hidden twin is a no-op that LOOKS like a successful click (measured 2026-12-08:
                  # `click:frameReuse` answered point 50,16 with no error while the checkbox never changed). The flag
                  # makes the failure readable at the call site.
                  "pressable": bool(widget.isVisible()) if widget is not None else False,
                  "button": "right" if right else "left"}
        if widget is None:
            report["error"] = "widget not found"
            _finish(report)
            print(f"capture-server: click {target!r} -> widget not found", flush=True)
            return
        if not coords.strip():
            # `click:<objectName>` presses the control's own centre: a probe names WHAT to press, not where it is, and
            # the coordinates it guesses are the thing that keeps going wrong (measured 2026-12-08: three clicks at
            # hand-read points opened a file dialog instead of the row menu).
            point = QPoint(widget.width() // 2, widget.height() // 2)
            coords = f"{point.x()},{point.y()}"
            report["point"] = coords
        try:
            x, y = (int(value) for value in coords.split(","))
        except ValueError:
            report["error"] = "point is not x,y"
            _finish(report)
            return
        point = QPoint(x, y)
        hit = widget.childAt(point)
        report["hit"] = {"class": type(hit).__name__, "name": hit.objectName()} if hit is not None else None
        report["target_size"] = [widget.width(), widget.height()]
        # The geometry chain: a painted list is three widgets deep, and a press that never reaches the rows widget looks
        # exactly like "the click was ignored".
        chain = []
        rows = getattr(widget, "_rows", None)
        # A toolkit `Button` carries `_rows` too - a LIST of content rows, not the painted rows widget. Reading
        # `.x()` off it raised, and the exception took the whole poll loop (the channel) down with it (measured
        # 2026-11-23: `click:previewPauseButton@20,20` and then every later request timed out).
        if rows is not None and not isinstance(rows, QWidget):
            rows = None
        if rows is not None:
            chain.append({"what": "rows", "geom": [rows.x(), rows.y(), rows.width(), rows.height()],
                          "parent": type(rows.parent()).__name__,
                          "in_list": [rows.mapTo(widget, QPoint(0, 0)).x(), rows.mapTo(widget, QPoint(0, 0)).y()],
                          # What makes Qt SKIP a widget for mouse delivery (childAt ignores both of these, so a
                          # "childAt says _Rows" answer is not proof that the press lands there):
                          "enabled": bool(rows.isEnabled()), "visible": bool(rows.isVisible()),
                          "mouse_transparent": bool(rows.testAttribute(
                              Qt.WidgetAttribute.WA_TransparentForMouseEvents)),
                          })
        scroll = getattr(widget, "_scroll", None)
        if scroll is not None and not isinstance(scroll, QWidget):
            scroll = None
        if scroll is not None:
            viewport = scroll.viewport()
            chain.append({
                "what": "scroll", "geom": [scroll.x(), scroll.y(), scroll.width(), scroll.height()],
                "viewport": [viewport.x(), viewport.y(), viewport.width(), viewport.height()],
                # The attribute that makes Qt SKIP a widget for mouse delivery lives on EVERY level of the chain:
                # a transparent scroll area keeps the press at the list, and no child ever sees it.
                "scroll_transparent": bool(scroll.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)),
                "viewport_transparent": bool(viewport.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)),
                "scroll_enabled": bool(scroll.isEnabled()), "viewport_enabled": bool(viewport.isEnabled()),
            })
        report["geometry"] = chain
        # WHERE the press actually lands: `childAt` is this script's guess, an event filter is the platform's answer.
        from PySide6.QtCore import QEvent, QObject

        delivered = []

        class _Tap(QObject):
            def eventFilter(self, obj, event):
                if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
                    delivered.append((event.type().name, type(obj).__name__, obj.objectName()))
                return False

        tap = _Tap()
        # Move the POINTER to the point before pressing. Qt's own hit-test then agrees with the press, and any widget
        # that reads `QCursor.pos()` (a hover rule that must survive its own child control, the deck card's rail
        # button) sees where the click is instead of the stale position - a synthetic press otherwise hid the very
        # control it was aiming at (measured 2026-12-07).
        QCursor.setPos(widget.mapToGlobal(point))
        QApplication.instance().installEventFilter(tap)
        try:
            # Through the WINDOW, not the widget: `QTest.mouseClick(some_widget, ...)` posts straight to that widget,
            # which is how an offscreen test can "prove" a click on a row that the platform would deliver elsewhere.
            # The window handle goes through Qt's own hit-testing - the same path a real mouse takes.
            target_window = window.windowHandle()
            window_point = widget.mapTo(window, point)
            # A control below the fold maps to a point OUTSIDE the window and Qt refuses the event ("Mouse event at
            # 353, 1100 occurs outside target window (1163x700)", measured 2026-12-08): `addToRenderQueueButton` lives
            # at the bottom of the settings form. Bring it into view through its own scroll area, then re-map.
            if not window.rect().contains(window_point):
                from PySide6.QtWidgets import QAbstractScrollArea

                ancestor = widget.parentWidget()
                while ancestor is not None and not isinstance(ancestor, QAbstractScrollArea):
                    ancestor = ancestor.parentWidget()
                if isinstance(ancestor, QAbstractScrollArea):
                    viewport = ancestor.viewport()
                    top = widget.mapTo(viewport, QPoint(0, 0)).y()
                    bar = ancestor.verticalScrollBar()
                    bar.setValue(max(bar.minimum(), min(bar.maximum(),
                                                    bar.value() + top - (viewport.height() - widget.height()) // 3)))
                    for _ in range(4):
                        QApplication.processEvents()
                    window_point = widget.mapTo(window, point)
                    report["scrolled"] = {"area": ancestor.objectName(), "value": bar.value()}
            QTest.mouseClick(target_window,
                             Qt.MouseButton.RightButton if right else Qt.MouseButton.LeftButton,
                             Qt.KeyboardModifier.NoModifier, window_point)
            for _ in range(6):
                QApplication.processEvents()
        finally:
            QApplication.instance().removeEventFilter(tap)
        report["delivered"] = delivered[:6]
        selected = getattr(widget, "selectedRows", None)
        report["selectedRows"] = sorted(selected()) if callable(selected) else None
        report["currentRow"] = widget.currentRow() if hasattr(widget, "currentRow") else None
        _finish(report)
        print(f"capture-server: click {target}@({x},{y}) -> hit={report['hit']} selected={report['selectedRows']}", flush=True)

    def hold(spec: str) -> None:
        """Press the left button and LEAVE IT DOWN: `hold:<objectName>@x,y` (pair it with `release:`).

        The LMB compare is a hold, not a click: the pane shows the source while the button is down and clears it on
        release (`VideoPreviewSurface.mousePressEvent`/`mouseReleaseEvent`), so a `click:` is unobservable - the flash is
        gone before a grab and the report would read "nothing happened". Measured 2026-11-24: the user's compare report
        ("a couple of frames of desync, or the current upscale frame") had no instrument at all until this verb existed.
        """
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QWidget

        target, _, coords = spec.partition("@")
        # VISIBLE-first, like `click:`/`hover:`: a name can exist twice in a stacked page, and pressing the hidden
        # copy maps the point into the wrong widget - measured 2026-12-02, `hold:previewLabel@350,300` landed on the
        # queue ROW (the pane's own log had no "hold on" at all) while `click:previewLabel@350,300` reached the pane.
        matches = window.findChildren(QWidget, target.strip())
        widget = next((candidate for candidate in matches if candidate.isVisible()), matches[0] if matches else None)
        report = {"stamp": _stamp(), "kind": "hold", "target": target.strip(), "error": None,
                  "matches": len(matches)}
        if widget is None or "," not in coords:
            report["error"] = "widget not found" if widget is None else "expected x,y"
            _finish(report)
            return
        try:
            x, y = (int(value) for value in coords.split(",", 1))
        except ValueError:
            report["error"] = "point is not x,y"
            _finish(report)
            return
        point = widget.mapTo(window, QPoint(x, y))
        # WHO GOT THE PRESS: the same event-filter tap `click:` carries. Without it a hold that lands nowhere looks
        # exactly like a hold the app ignored, and the two need opposite fixes (measured 2026-12-02: `hold:` on the
        # preview pane reported success while the pane's own `mousePressEvent` never ran).
        from PySide6.QtCore import QEvent, QObject

        delivered: list = []

        class _Tap(QObject):
            def eventFilter(self, obj, event):
                if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
                    delivered.append((event.type().name, type(obj).__name__, obj.objectName()))
                return False

        tap = _Tap()
        QApplication.instance().installEventFilter(tap)
        try:
            QTest.mousePress(window.windowHandle(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
            for _ in range(6):
                QApplication.processEvents()
        finally:
            QApplication.instance().removeEventFilter(tap)
        state["held_point"] = point
        report["point"] = [point.x(), point.y()]
        report["delivered"] = delivered[:6]
        _finish(report)
        print(f"capture-server: hold {target.strip()}@({x},{y})", flush=True)

    def release(spec: str = "") -> None:
        """Release the button `hold:` left down. `release:` alone releases at the held point."""
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QWidget

        report = {"stamp": _stamp(), "kind": "release", "error": None}
        point = state.pop("held_point", None)
        if point is None:
            report["error"] = "no button is held"
            _finish(report)
            return
        target, _, coords = spec.partition("@")
        widget = window.findChild(QWidget, target.strip()) if target.strip() else None
        if widget is not None and "," in coords:
            try:
                x, y = (int(value) for value in coords.split(",", 1))
                point = widget.mapTo(window, QPoint(x, y))
            except ValueError:
                pass
        QTest.mouseRelease(window.windowHandle(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        for _ in range(4):
            QApplication.processEvents()
        _finish(report)
        print(f"capture-server: release at ({point.x()},{point.y()})", flush=True)

    def wheel(spec: str) -> None:
        """Turn the wheel over a widget point: `wheel:<objectName>@x,y[:delta]` (see `wheel_spec`).

        Delivered as a real `QWheelEvent` to the widget, the same object a physical notch produces, so the pane's own
        handler runs and its answer is observable: `accepted` says whether the gesture was consumed (a zoom) or dropped
        (the half that used to ignore the wheel).
        """
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtWidgets import QWidget

        target, point, delta, error = wheel_spec(spec)
        report = {"stamp": _stamp(), "kind": "wheel", "target": target, "error": error,
                  "point": None if point is None else [point[0], point[1]], "delta": delta}
        widget = window.findChild(QWidget, target) if target else None
        if widget is None:
            report["error"] = report["error"] or "widget not found"
            _finish(report)
            print(f"capture-server: wheel {target!r} -> {report['error']}", flush=True)
            return
        if point is None:
            _finish(report)
            return
        local = QPointF(float(point[0]), float(point[1]))
        event = QWheelEvent(local, QPointF(widget.mapToGlobal(QPoint(point[0], point[1]))),
                            QPoint(0, 0), QPoint(0, delta),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(widget, event)
        for _ in range(4):
            QApplication.processEvents()
        report["accepted"] = bool(event.isAccepted())
        _finish(report)
        print(f"capture-server: wheel {target}@({point[0]},{point[1]}) delta={delta} "
              f"accepted={report['accepted']}", flush=True)

    def drag(spec: str) -> None:
        """A real drag through the window: `drag:<objectName>@x1,y1>dydx...` - `x1,y1:x2,y2`.

        The rubber band is the gesture the user asked for, and it cannot be proven any other way: a synthetic move sent
        straight to a widget bypasses the application filter that makes the band keep tracking.
        """
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QWidget

        target, _, coords = spec.partition("@")
        widget = window.findChild(QWidget, target.strip())
        report = {"stamp": _stamp(), "kind": "drag", "target": target.strip(), "error": None}
        if widget is None or ":" not in coords:
            report["error"] = "widget not found" if widget is None else "expected x1,y1:x2,y2"
            _finish(report)
            return
        try:
            start_text, end_text = coords.split(":", 1)
            x1, y1 = (int(v) for v in start_text.split(","))
            x2, y2 = (int(v) for v in end_text.split(","))
        except ValueError:
            report["error"] = "points are not x,y:x,y"
            _finish(report)
            return
        target_window = window.windowHandle()
        p1 = widget.mapTo(window, QPoint(x1, y1))
        p2 = widget.mapTo(window, QPoint(x2, y2))
        QTest.mousePress(target_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p1)
        for step in range(1, 5):
            QApplication.processEvents()
            mid = QPoint(p1.x() + (p2.x() - p1.x()) * step // 4, p1.y() + (p2.y() - p1.y()) * step // 4)
            QTest.mouseMove(target_window, mid, 10)
        QTest.mouseRelease(target_window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p2)
        for _ in range(8):
            QApplication.processEvents()
        selected = getattr(widget, "selectedRows", None)
        report["selectedRows"] = sorted(selected()) if callable(selected) else None
        _finish(report)
        print(f"capture-server: drag {target}@({x1},{y1})->({x2},{y2}) selected={report['selectedRows']}", flush=True)

    def drag_widget(spec: str) -> None:
        """A drag sent to the WIDGET itself: `dragwidget:<objectName>@x1,y1:x2,y2[#shot:<path>]`.

        `drag:` presses the QWindow, which is what the rubber band needs (the band is kept alive by an
        application-wide filter, and only a window-level press reaches it). A gesture that lives in a WIDGET-local
        filter - the queue's row drag - gets no motion from that path: the row never becomes the event's destination,
        so the press is the last thing it sees (measured 2026-12-10 on the leased display: `drag:queueRow0@30,22:30,200`
        left the queue order untouched, while `click:queueRow2@30,22` selected the row).

        This verb presses, moves and releases on the widget, so the move really arrives at its filter. `#shot:<path>`
        photographs the ROOT window with the button still down - the ghost and the landing line are on screen only
        between the last move and the release, so a shot taken afterwards would show neither.
        """
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QWidget

        shot_path = None
        if "#shot:" in spec:
            spec, _, shot_path = spec.partition("#shot:")
        target, _, coords = spec.partition("@")
        matches = window.findChildren(QWidget, target.strip())
        widget = next((candidate for candidate in matches if candidate.isVisible()), matches[0] if matches else None)
        report = {"stamp": _stamp(), "kind": "dragwidget", "target": target.strip(), "error": None, "shot": None,
                  "dragging": None, "landing": None, "ghost": None, "line": None}
        if widget is None or ":" not in coords:
            report["error"] = "widget not found" if widget is None else "expected x1,y1:x2,y2"
            _finish(report)
            return
        try:
            start_text, end_text = coords.split(":", 1)
            x1, y1 = (int(value) for value in start_text.split(","))
            x2, y2 = (int(value) for value in end_text.split(","))
        except ValueError:
            report["error"] = "points are not x,y:x,y"
            _finish(report)
            return
        p1, p2 = QPoint(x1, y1), QPoint(x2, y2)
        # The state lives on the TABLE that owns the gesture, not on the row the press is addressed to: reading it off
        # the row answered "no drag" for a drag that was moving the queue (measured 2026-12-10).
        owner = widget
        while owner is not None and not hasattr(owner, "_dragging"):
            owner = owner.parentWidget()
        QTest.mousePress(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p1)
        for step in range(1, 5):
            QApplication.processEvents()
            mid = QPoint(p1.x() + (p2.x() - p1.x()) * step // 4, p1.y() + (p2.y() - p1.y()) * step // 4)
            QTest.mouseMove(widget, mid, 10)
        QApplication.processEvents()
        report["dragging"] = bool(getattr(owner, "_dragging", False))
        report["landing"] = getattr(owner, "_drag_landing", None)
        ghost = getattr(owner, "_ghost", None)
        report["ghost"] = None if ghost is None else {"visible": bool(ghost.isVisible()),
                                                     "size": [ghost.width(), ghost.height()]}
        line = getattr(owner, "_drop_line", None)
        report["line"] = None if line is None else {"visible": bool(line.isVisible()),
                                                    "geometry": [line.x(), line.y(), line.width(), line.height()]}
        if shot_path:
            try:
                screen = QGuiApplication.primaryScreen()
                screen.grabWindow(0).save(shot_path)
                report["shot"] = shot_path
            except Exception as exc:  # pragma: no cover - a display that refuses a root grab
                report["error"] = f"shot failed: {exc}"
        QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p2)
        for _ in range(8):
            QApplication.processEvents()
        try:
            import os as _os

            report["order"] = [_os.path.basename(str(getattr(row, "inputFile", "") or ""))
                               for row in window.renderQueue.getQueue()]
        except Exception:  # pragma: no cover - a window without a queue
            report["order"] = None
        _finish(report)
        print(f"capture-server: dragwidget {target}@({x1},{y1})->({x2},{y2}) dragging={report['dragging']} "
              f"landing={report['landing']}", flush=True)

    def pick_model(_spec: str = "") -> None:
        """Put the app in the state a person would queue from: `model:` - a stage on and a model chosen.

        The queue refuses a folder with "Please select at least one model!" and reports the whole batch as a shortfall,
        so a probe that presses Add on a fresh window measures the model gate instead of the folder add (measured
        2026-12-08: 0 rows, which read as "the mid-read press is broken" until the gate was named). This answers the
        stage and the model it settled on, so the state is visible at the call site.
        """
        select_a_model()
        general = window.page_handles.general
        combo = general.upscaleModelComboBox
        _finish({"stamp": _stamp(), "kind": "model", "upscale": bool(general.upscaleCheckBox.isChecked()),
                 "model": combo.currentText(), "index": combo.currentIndex(), "count": combo.count()})
        print(f"capture-server: model -> upscale={general.upscaleCheckBox.isChecked()} "
              f"model={combo.currentText()!r}", flush=True)

    def press_control(name: str) -> None:
        """Press a button through its own `click()`: `press:<objectName>`.

        The coordinate press has to hit-test through the window, and a control inside a long scrolling form maps to a
        point that lands on whatever is painted there (measured 2026-12-08: `click:addToRenderQueueButton` delivered to
        `videoInfoRunReadouts`, the bottom bar, not the button). A button's own `click()` is the same slot a mouse press
        runs, it is what the app's own preview button is driven with, and it cannot silently hit a neighbour - which is
        what a proof that "the press happened during the read" needs.
        """
        from PySide6.QtWidgets import QWidget

        matches = window.findChildren(QWidget, name)
        widget = next((candidate for candidate in matches if candidate.isVisibleTo(window)),
                      matches[0] if matches else None)
        report = {"stamp": _stamp(), "kind": "press", "target": name, "found": len(matches), "error": None,
                  "pressable": bool(widget.isVisible()) if widget is not None else False}
        if widget is None:
            report["error"] = "widget not found"
            _finish(report)
            return
        report["enabled"] = bool(widget.isEnabled())
        # The press goes through the SAME modal gate as a coordinate click: `addToRenderQueueButton` can open the
        # overwrite question, which parks the GUI thread and then every later verb times out while the window looks
        # alive (measured 2026-12-08: `press:addToRenderQueueButton` answered nothing at all, and `start:` and `rows:`
        # timed out behind it). A refused press is an answer; a hung channel is not.
        refusal = start_press_refusal(window, f"click:{name}", kind="press")
        if refusal is not None:
            refusal["stamp"] = _stamp()
            refusal["target"] = name
            _finish(refusal)
            print(f"capture-server: press {name!r} refused: {refusal.get('refused')}", flush=True)
            return
        clicker = getattr(widget, "click", None)
        if callable(clicker):
            clicker()
        else:
            report["error"] = "not a pressable control"
            _finish(report)
            return
        for _ in range(6):
            QApplication.processEvents()
        _finish(report)
        print(f"capture-server: press {name!r} -> enabled={report['enabled']} visible={report['pressable']}",
              flush=True)

    def load_batch(path: str) -> None:
        """Start a FOLDER load and answer at once: `batch:<folder>`.

        `queue:` waits for the batch probe before pressing Add - it is a measurement tool, not a gesture - so it cannot
        reproduce the gesture a defect is about: pressing Add WHILE the folder is still being read. This starts the
        same `loadVideo(path, multi_file=True)` the file dialog starts and answers immediately with how many files the
        scan found and whether the probe is still running, so a probe can press Add in the middle of it.
        """
        import os as _os

        report = {"stamp": _stamp(), "kind": "batch", "path": path, "error": None, "files": None, "probing": None}
        if not _os.path.isdir(path):
            report["error"] = "not a directory"
            _finish(report)
            return
        from ...media.video_scan import video_files

        report["files"] = len(video_files(path))
        window.loadVideo(path, multi_file=True)
        for _ in range(4):
            QApplication.processEvents()
        probe = getattr(window, "_batchProbe", None)
        report["probing"] = bool(probe is not None and probe.isRunning())
        report["rows"] = len(window.renderQueue.getQueue())
        _finish(report)
        print(f"capture-server: batch {path!r} -> files={report['files']} probing={report['probing']}", flush=True)

    def queue_rows(_spec: str = "") -> None:
        """The queue as data: `rows:` - count, per-row status, and the folder's refused files BY NAME.

        The refusals live in `batchSkipped` and are only spoken in a toast at add time; a probe that has to answer
        "were the refusals named" cannot read a toast that has already expired (measured 2026-12-08).
        """
        import os as _os

        rows = []
        for row in window.renderQueue.getQueue():
            rows.append({"file": _os.path.basename(str(getattr(row, "inputFile", "") or "")),
                         "status": getattr(getattr(row, "state", None), "status", "pending")})
        skipped = [_os.path.basename(str(path)) for path in (getattr(window, "batchSkipped", None) or [])]
        probe = getattr(window, "_batchProbe", None)
        _finish({"stamp": _stamp(), "kind": "rows", "count": len(rows), "rows": rows, "refused": skipped,
                 "probing": bool(probe is not None and probe.isRunning())})
        print(f"capture-server: rows -> {len(rows)} row(s), refused={skipped}", flush=True)

    def queue_rows_snapshot(_spec: str = "") -> None:
        """The queue's store snapshot: `queue:rows` - the eight numbers the table paints, without the table.

        The older `rows:` verb answers the folder add's own question (names and refused files, read off the window);
        this one answers the STORE's question, from `QueueService.rows()` and nothing else, so a caller with no
        window can read the queue it commands. `queue:show` is parsed first, hence the exact-match branch.
        """
        report = queue_rows_payload(window)
        _finish(report)
        print(f"capture-server: queue:rows -> {len(report['rows'])} row(s)", flush=True)

    def queue(spec: str, request_id: str | None = None) -> None:
        """Load a folder into the queue: `queue:<folder-or-file>` - the user's own clicks, without a file dialog.

        A repaint artifact cannot be reproduced through `window.grab()` (it re-renders the tree and never reads the
        backing store), so the live app has to be put into the state that shows it: several rows queued, some selected.

        The answer is 0.1-20 s late (the batch probe has to finish), so it carries the id the dispatch handed over: it
        used to be published under whichever request was current when the timer fired (measured 2026-11-27: the answer
        for `q1` was written into another request's file, and `answers/q1.json` never appeared).
        """
        import os as _os

        path = spec.strip()
        report = {"stamp": _stamp(), "kind": "queue", "path": path, "error": None, "rows": 0,
                  "request_id": request_id}
        if not _os.path.exists(path):
            report["error"] = "path does not exist"
            _finish(report)
            return
        if _os.path.isdir(path):
            window.loadVideo(path, multi_file=True)
        else:
            window.loadVideo(path)
        out = "/tmp/rve/live-queue-out"
        _os.makedirs(out, exist_ok=True)
        # Through the user (`src/core/output_path.py`), which is the only writer of the path field. The field carries a
        # PATH, so the folder's own row keeps its name: `addToRenderQueue` takes `dirname(field)` for a batch, and the
        # bare folder used to send the outputs one level up, to `/tmp/rve`.
        from ...core import output_path as _output_path

        _output_path.store_user_path(window.settings, _os.path.join(out, "verb-queue.mkv"))
        _output_path.show_path(window.page_handles.general, _os.path.join(out, "verb-queue.mkv"))

        def add(ticks: int = 0) -> None:
            try:
                _add(ticks)
            except Exception as exc:
                # A timer callback is outside `dispatch`'s try/except: an exception here used to end the chain with
                # the request unanswered. A named error is an answer, silence is not.
                report["error"] = f"{type(exc).__name__}: {exc}"
                _finish(report)
                print(f"capture-server: queue {path} failed: {report['error']}", flush=True)

        def _add(ticks: int) -> None:
            probe = getattr(window, "_batchProbe", None)
            # A SINGLE file is read on its own async probe (`videoProbePending`), and `addToRenderQueue` refuses while
            # it is set - "Still reading the file...". Waiting only for the batch probe made `queue:<file>` add nothing
            # and report it as "no model selected" (measured 2026-12-08: 0 rows for a valid clip on a queue with a
            # model already ticked).
            pending = getattr(window, "videoProbePending", None)
            waiting = (probe is not None and probe.isRunning()) or bool(pending)
            if waiting and ticks < 200:
                QTimer.singleShot(100, lambda: add(ticks + 1))
                return

            def refuse(required: OverwriteRequired) -> None:
                # No row, no file, no dialog: the window's own derivation produced the typed refusal, so the
                # answer names THAT file with the dialog's own sentence.
                report["error"] = required.message
                report["refused"] = "overwrite"
                report["output"] = required.paths[0] if required.paths else None
                report["rows"] = window.page_handles.queue.renderQueueListWidget.count()
                _finish(report)
                print(f"capture-server: queue {path} refused, {report['output']} exists "
                      f"(the add would open a modal on the GUI thread)", flush=True)

            refusal = add_to_queue(window)
            if refusal is not None:
                refuse(refusal)
                return
            if window.page_handles.queue.renderQueueListWidget.count() == 0:
                # No op runs without a model selected; the probe is a measurement tool, so it states one instead of
                # reporting "0 rows" with no reason.
                report["error"] = "nothing added (no model selected?)"
                box = window.page_handles.general.upscaleCheckBox
                combo = window.page_handles.general.upscaleModelComboBox
                box.setChecked(True)
                if combo.count():
                    combo.setCurrentIndex(combo.count() - 1)
                refusal = add_to_queue(window)
                if refusal is not None:
                    refuse(refusal)
                    return
            report["rows"] = window.page_handles.queue.renderQueueListWidget.count()
            report["files"] = [row.inputFile for row in window.renderQueue.getQueue()]
            _finish(report)
            print(f"capture-server: queue {path} -> {report['rows']} rows", flush=True)

        QTimer.singleShot(100, add)

    def start_job(action: str) -> None:
        """`start:render` - start the render queue through the user's own start control.

        Answers immediately with what the click did (`started`, `method`, `render_state`, `queue_rows`, `output`); the
        caller then polls `state:preview` for the pane and `state:preview_timeline` for the bar. `job:pause` and
        `job:resume` are deliberately absent: those are the same toggle in other states, and a probe that needs them can
        say so instead of guessing which way a click will flip this time.

        When an output file already exists the button would open the overwrite modal, which a headless display can never
        dismiss: `start_render_job` refuses instead (`started: false`, the question as `error`, the path as `output`)
        and this verb keeps answering, as does every verb after it.
        """
        wanted = (action or "render").strip() or "render"
        if wanted not in ("render", "start"):
            _finish({"stamp": _stamp(), "kind": "job", "started": False, "method": None,
                     "render_state": None, "queue_rows": None, "output": None,
                     "error": f"unknown start action {wanted!r} (expected 'render')"})
            return
        report = start_render_job(window)
        report["stamp"] = _stamp()
        _finish(report)

    def select(spec: str) -> None:
        """Select rows by index: `select:renderQueueListWidget@0,1,2`."""
        from PySide6.QtWidgets import QWidget

        target, _, rows = spec.partition("@")
        widget = window.findChild(QWidget, target.strip())
        try:
            indices = [int(part) for part in rows.split(",") if part.strip()]
        except ValueError:
            indices = []
        report = {"stamp": _stamp(), "kind": "select", "error": None}
        if widget is None or not hasattr(widget, "setSelectedRows"):
            report["error"] = "no such list"
        else:
            widget.setSelectedRows(indices)
            for _ in range(6):
                QApplication.processEvents()
            report["selectedRows"] = widget.selectedRows()
        _finish(report)
        print(f"capture-server: select {spec} -> {report.get('selectedRows')}", flush=True)

    def show_row(spec: str) -> None:
        """Show a queue row the way a click does: `queue:show 0`; `queue:show none` empties the field.

        Why this exists (2026-12-12): `select:` answers `selectedRows` but a bare selection does NOT make a row current
        and does not make the Render Queue tab current, so the queue pane never shows the item and the
        `queue pane: show_item ... position=` line - the one a live proof of the item's remembered moment needs -
        never appears. The Process page's tab buttons carry no `objectName` and report `visible: false`, so `press:`
        cannot reach them either.

        `queue:show none` is the EMPTY field: the queue tab takes the pane, the remembered path is cleared and the
        request byte is re-asserted, so an export's renderer stops staging (`wanted=0`) instead of waiting for an
        owner read that would never withdraw it (wave W4c2, B.6).
        """
        from PySide6.QtWidgets import QWidget

        report = {"stamp": _stamp(), "kind": "queue_show", "error": None, "index": None, "count": None,
                  "position": None, "tab": None}
        widget = window.findChild(QWidget, "renderQueueListWidget")
        if widget is None:
            report["error"] = "no queue list"
            _finish(report)
            return
        # The page IS a window attribute (`start:render` drives it through the same read): `ProcessTab` is not a
        # QWidget, so a `findChildren` scan can never find it.
        tab = getattr(window, "processTab", None)
        ensure = getattr(tab, "_ensure_queue", None)

        def activate_queue_tab():
            """Make the Render Queue tab current: the pane shows an item only while ITS tab owns the pane."""
            for child in window.findChildren(QWidget):
                if type(child).__name__ != "TopTabBar":
                    continue
                setter = getattr(child, "setCurrentIndex", None)
                if not callable(setter):
                    return None
                chosen = 2                     # General, Encoder Options, Render Queue, Logs
                text_of = getattr(child, "tabText", None)
                if callable(text_of):
                    for i in range(int(getattr(child, "count", lambda: 0)())):
                        if "queue" in str(text_of(i) or "").lower():
                            chosen = i
                            break
                setter(chosen)
                for _ in range(4):
                    QApplication.processEvents()
                return chosen
            return None

        if str(spec or "").strip().lower() in ("none", "empty", ""):
            report["empty"] = True
            report["tab"] = activate_queue_tab()
            controller = ensure() if callable(ensure) else None
            clearer = getattr(controller, "show_item", None)
            if not callable(clearer):
                report["error"] = "no queue controller"
                _finish(report)
                return
            clearer("")                      # clears the remembered path and announces the empty field
            wanted = getattr(tab, "_update_display_wanted", None)
            if callable(wanted):
                wanted()                     # the byte is the engine's answer, asked now, not at the next tick
            for _ in range(4):
                QApplication.processEvents()
            report["position"] = getattr(tab, "_queue_pane_position", None)
            _finish(report)
            print(f"capture-server: queue:show none -> empty field, position={report.get('position')}", flush=True)
            return
        try:
            index = max(0, int(str(spec or "0").strip()))
        except ValueError:
            index = 0
        report["index"] = index
        report["count"] = widget.count() if callable(getattr(widget, "count", None)) else None
        # The list's own click path (`RenderQueueTable.select`, `src/ui/widgets/queue_table/table.py`); `setCurrentRow` is the
        # double-shaped fallback for a bare `QListWidget` double.
        table_select = getattr(widget, "select", None)
        mover = getattr(widget, "setCurrentRow", None)
        if callable(table_select):
            try:
                table_select(index)
            except TypeError:
                table_select(index, modifiers=None)
            report["via"] = "table"
        elif callable(mover):
            mover(index)
            report["via"] = "list"
        else:
            report["error"] = "the queue list is not a list"
            _finish(report)
            return
        report["tab"] = activate_queue_tab()
        for _ in range(10):
            QApplication.processEvents()
        report["position"] = getattr(tab, "_queue_pane_position", None)
        report["playing"] = getattr(tab, "_preview_paused", None)
        _finish(report)
        print(f"capture-server: queue:show {index} -> {report.get('position')}", flush=True)

    def move(direction: str) -> None:
        """Run the queue's Move Up / Move Down on the current selection: `move:up`."""
        queue_model = window.renderQueue
        before = [row.inputFile for row in queue_model.getQueue()]
        # The store's command goes through the ONE service (Q3): the channel is a consumer of the queue's API, not a
        # second boundary over the store. The view is refreshed by the store's own hook; the wire shape is unchanged.
        moved = queue_service(window).move(direction.strip())
        for _ in range(8):
            QApplication.processEvents()
        widget = window.page_handles.queue.renderQueueListWidget
        _finish({"stamp": _stamp(), "kind": "move", "moved": bool(moved),
                 "rows": widget.count(), "selectedRows": widget.selectedRows(),
                 "order": [row.inputFile for row in queue_model.getQueue()],
                 "changed": before != [row.inputFile for row in queue_model.getQueue()]})
        print(f"capture-server: move {direction} -> moved={moved} selected={widget.selectedRows()}", flush=True)

    def cancel_job(spec: str = "") -> None:
        """Cancel the selected row and KEEP it in the queue: `canceljob:` (a running job is stopped too).

        The menu performs the same two acts on `queue.cancel`; this verb exists so a live session can verify the MODEL
        path without pixel-hunting a popup (the menu's own rows are pinned by `test_queue_menu`).
        """
        from ..tabs.ProcessTab import queue_job_status

        queue_model = window.renderQueue
        service = queue_service(window)
        rendering = queue_job_status(queue_model) == "rendering"
        cancelled = service.cancel()
        if rendering and cancelled:
            tab = getattr(window, "processTab", None)
            killer = getattr(tab, "killRenderProcess", None)
            if callable(killer):
                killer()
        for _ in range(10):
            QApplication.processEvents()
        widget = window.page_handles.queue.renderQueueListWidget
        _finish({"stamp": _stamp(), "kind": "canceljob", "cancelled": int(cancelled),
                 "was_rendering": bool(rendering), "rows": widget.count(),
                 "statuses": [row.status for row in service.rows()],
                 "selectedRows": widget.selectedRows()})
        print(f"capture-server: canceljob -> cancelled={cancelled} was_rendering={rendering}", flush=True)

    def requeue_job(_spec: str = "") -> None:
        """Put the selected cancelled/failed row back to work: `requeue:`."""
        service = queue_service(window)
        requeued = service.requeue()
        for _ in range(8):
            QApplication.processEvents()
        widget = window.page_handles.queue.renderQueueListWidget
        _finish({"stamp": _stamp(), "kind": "requeue", "requeued": int(requeued),
                 "statuses": [row.status for row in service.rows()],
                 "selectedRows": widget.selectedRows()})
        print(f"capture-server: requeue -> {requeued}", flush=True)

    def where(_spec: str = "") -> None:
        """Which code is actually RUNNING: `where:` - paths, commits, and the revision of the toolkit in memory.

        "Am I on the right checkout?" cannot be answered by looking at a screenshot, and a process started before a fix
        keeps running the old modules: this answer names the file each module came from, the git commit of every repo
        involved, and whether the functions the fix added exist in the loaded copy.
        """
        import subprocess as _subprocess
        import sys as _sys

        def repo_state(path: str) -> dict:
            root = os.path.dirname(os.path.dirname(os.path.abspath(path)))
            try:
                head = _subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                                       capture_output=True, text=True, timeout=5).stdout.strip()
                branch = _subprocess.run(["git", "-C", root, "rev-parse", "--abbrev-ref", "HEAD"],
                                         capture_output=True, text=True, timeout=5).stdout.strip()
                dirty = _subprocess.run(["git", "-C", root, "status", "--porcelain"],
                                        capture_output=True, text=True, timeout=5).stdout.strip()
            except Exception as error:
                return {"root": root, "error": str(error)}
            return {"root": root, "head": head, "branch": branch, "dirty_files": len(dirty.splitlines())}

        report = {"stamp": _stamp(), "kind": "where", "executable": _sys.executable,
                  "argv0": _sys.argv[0], "python": _sys.version.split()[0], "modules": {}}
        for name in ("sli_ui_toolkit", "sli_ui_toolkit.ui.widgets.composite.top_tab_bar.host",
                     "sli_ui_toolkit.ui.widgets.composite.text_list_widget"):
            module = _sys.modules.get(name)
            path = getattr(module, "__file__", None) if module is not None else None
            report["modules"][name] = {"file": path, "loaded": module is not None}
        host_module = _sys.modules.get("sli_ui_toolkit.ui.widgets.composite.top_tab_bar.host")
        report["host_has_fit_pages"] = bool(host_module and hasattr(host_module.TopTabHost, "_fit_pages"))
        widget_module = _sys.modules.get("sli_ui_toolkit.ui.widgets.composite.text_list_widget")
        report["rows_fill_present"] = bool(widget_module and hasattr(widget_module.TextListWidget, "fill_colour"))
        toolkit_file = report["modules"].get("sli_ui_toolkit", {}).get("file")
        report["toolkit_repo"] = repo_state(toolkit_file) if toolkit_file else None
        report["app_repo"] = repo_state(_sys.argv[0])
        _finish(report)
        print(f"capture-server: where -> app {report['app_repo'].get('head')} toolkit "
              f"{report['toolkit_repo'].get('head') if report['toolkit_repo'] else 'n/a'}", flush=True)

    def tail_state() -> None:
        """The live preview reader's own state: `tail:`.

        "The pane shows nothing" has four different causes - no reader, a file that will not open, a reader that
        opened and read nothing, a reader that is held by the transport - and they look identical from outside. This
        answer tells them apart without a screenshot.
        """
        tab = getattr(window, "processTab", None)
        tail = getattr(tab, "_live_tail", None) if tab is not None else None
        report = {"stamp": _stamp(), "kind": "tail", "path": getattr(tab, "_live_tail_path", None),
                  "wanted": bool(getattr(tab, "_live_tail_wanted", False)), "paused": None,
                  "published": None, "produced": None, "thread": None, "reader": None, "error": None}
        if tail is None:
            report["error"] = "no live tail"
            _finish(report)
            return
        reader = getattr(tail, "_reader", None)
        report.update({
            "paused": bool(getattr(tail, "paused", False)),
            "published": int(getattr(tail, "published_frames", 0) or 0),
            "produced": float(getattr(tail, "produced_seconds", 0.0) or 0.0),
            "thread": "running" if tail.isRunning() else "stopped",
            "reader": None if reader is None else {
                "path": getattr(reader, "_path", None),
                "size": getattr(reader, "_size", None),
                "emitted": getattr(reader, "_emitted", None),
                "last_pts": getattr(reader, "_last_pts", None),
                "exhausted": getattr(reader, "_exhausted", None),
                "open_failures": getattr(reader, "_open_failures", None),
                "decode_failures": getattr(reader, "_decode_failures", None),
                "container": type(getattr(reader, "_container", None)).__name__,
            },
        })
        _finish(report)
        print(f"capture-server: tail {report}", flush=True)

    def combo_overlay(spec: str) -> None:
        """`combo:<objectName>[@open]` - dispatch only; the answer is `combo_overlay_answer`."""
        report = combo_overlay_answer(window, spec)
        _finish(report)
        overlay = report.get("overlay") or {}
        print(f"capture-server: combo {report.get('target')!r} -> expanded={report.get('expanded')} "
              f"overlay_visible={overlay.get('visible')} at_centre={overlay.get('at_centre')}", flush=True)

    def widget_state(name: str) -> None:
        """The interactive state of one named widget: `state:<objectName>`.

        Why: "not blocked during the render" is a claim about a WIDGET, not about a screenshot - a toolkit control paints
        the same pixels whether or not it is disabled, so a grab cannot tell them apart. This answer can: `enabled`,
        visibility, and the scroll range/value of whatever scrolls inside it.
        """
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QWidget

        # PREFER THE VISIBLE MATCH: the queue's `queueRow0` exists in the tab's table AND in the pane card's, and
        # `findChild` answers the first built - measured 2026-12-04, a probe read the hidden 100 px copy while the
        # user's 588 px row was on screen, so every coordinate it computed was wrong. `click:` has preferred the
        # visible match since 2026-12-02; `state:` now answers about the widget the user can see.
        matches = window.findChildren(QWidget, name.strip())
        target = next((candidate for candidate in matches if candidate.isVisible()),
                      matches[0] if matches else None)
        if target is None and name.strip() == window.objectName():
            target = window          # the window itself is not its own child
        report = {"stamp": _stamp(), "kind": "state", "target": name.strip(), "error": None}
        if target is None:
            report["error"] = "widget not found"
            _finish(report)
            print(f"capture-server: state {name!r} -> widget not found", flush=True)
            return
        from PySide6.QtCore import QPoint as _QPoint

        origin = target.mapToGlobal(_QPoint(0, 0))
        report.update({
            "class": type(target).__name__,
            # The widget's IDENTITY. "Is this the same object as before?" is a real question in a class of bugs this
            # channel keeps meeting (a menu rebuilt on every click looks exactly like a menu that never closed), and
            # geometry cannot answer it.
            "id": int(id(target)),
            "enabled": bool(target.isEnabled()),
            "visible": bool(target.isVisible()),
            # `hidden` is the widget's OWN show/hide state: `visible` is False when an ancestor is hidden too, so
            # "never shown" and "an ancestor is hidden" were indistinguishable (measured 2026-12-04: the quality
            # preset block read visible=False while its parent was visible).
            "hidden": bool(target.isHidden()),
            # The parent layout's index: -1 means the widget is NOT managed by it (a reparent removes the item, and a
            # widget left out of the layout keeps its creation size - measured 2026-12-04 on the quality preset block).
            "layout_index": (target.parentWidget().layout().indexOf(target)
                             if target.parentWidget() is not None
                             and target.parentWidget().layout() is not None else None),
            "size": [target.width(), target.height()],
            # Where the widget actually is on the screen: a screenshot diff of "does this pane move" needs the
            # rectangle, and the window can be placed anywhere on the X root by the environment.
            "global": [origin.x(), origin.y()],
            # The window's own attributes: `opaque_paint` is the flag that used to make the shell skip repaints.
            "parent": type(target.parentWidget()).__name__ if target.parentWidget() else None,
            "parent_name": target.parentWidget().objectName() if target.parentWidget() else None,
            "parent_size": [target.parentWidget().width(), target.parentWidget().height()]
            if target.parentWidget() else None,
            "opaque_paint": bool(target.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)),
            "translucent": bool(target.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)),
            "autofill": bool(target.autoFillBackground()),
        })
        scrub_report = getattr(target, "scrub_report", None)
        if callable(scrub_report):
            # A custom-painted control's own answer (the preview's scrubber): fractions, whether a drag is in flight,
            # the last ASK, and its recent actions. `value` above is the thumb alone, which cannot say whether a press
            # was refused or never arrived (measured 2026-11-26).
            try:
                report["scrub"] = scrub_report()
            except Exception as exc:  # a broken report must not take the channel down
                report["scrub"] = {"error": f"{type(exc).__name__}: {exc}"}
        is_checked = getattr(target, "isChecked", None)
        if callable(is_checked):
            try:
                report["checked"] = bool(is_checked())
            except Exception:
                pass
        progress = getattr(target, "_progress", None)
        if progress:
            # A pane's two time bases: (rendered, total, playhead, duration). "A seek holds while the renderer
            # advances" is a claim about `playhead` versus `rendered`, so the answer must carry both.
            report["progress"] = list(progress)
            # `strip_visible` / `strip` used to be reported here from the pane's own painted strip. That strip is gone
            # (2026-11-27, plan P3): the scrubber the window ships is the bar's `preview_timeline`, and the pane's bottom
            # band is a compare gesture, not a seek. Reporting a field that cannot be true - or one whose rectangle is
            # always absent - is the dead-state class the audit's §6.10 names, so the channel no longer advertises it;
            # a caller that wants the scrubber's box asks `state:preview_timeline`, which is the control that exists.
        # `toolTip` is here because a tooltip is text the channel could not read: proving a translated tooltip needs
        # the string, and hovering under Xvfb does not reliably pop one (measured 2026-11-24).
        # `playhead_fraction` / `played_fraction` are the scrubber's two facts (thumb and fill): a seek's bounce and its
        # fill lag are claims about those numbers, so the channel must be able to read them instead of guessing from a
        # screenshot (measured 2026-11-26).
        # The pointer's SHAPE is a state a text pane declares and no screenshot can show (the framebuffer capture
        # does not include the cursor): "a link has no hand" was reported 2026-12-08 and could not be read back.
        try:
            report["cursor"] = target.cursor().shape().name
        except Exception:
            pass
        for attr in ("count", "currentRow", "selectedRows", "selectedCount", "value", "text",
                     "currentIndex", "currentText", "toolTip",
                     "playhead_fraction", "played_fraction", "produced_fraction", "is_scrubbing"):
            getter = getattr(target, attr, None)
            if callable(getter):
                try:
                    value = getter()
                except Exception:
                    continue
                report[attr] = sorted(value) if isinstance(value, list) else value
        bar = getattr(target, "verticalScrollBar", None)
        if callable(bar):
            try:
                scroll = bar()
                report["scroll"] = {"value": int(scroll.value()), "max": int(scroll.maximum())}
            except Exception:
                pass
        _finish(report)
        print(f"capture-server: state {name!r} -> {report.get('enabled')} enabled", flush=True)

    def handle(wanted: str, request_id: str | None = None) -> None:
        # The legacy single file carries its id inside the verb (`state:x#abc`); a file under `requests/<id>`
        # carries it in its NAME, and its content is a verb verbatim (so `preview:<clip>#model=custom` keeps its
        # own `#`). `dispatch` parses the legacy form before it binds the answer id; the split stays here too so a
        # direct call (a test, a future caller) cannot answer under a different id than the one it was given.
        wanted, request_id = split_request_verb(wanted, request_id)
        if wanted == "windows:":
            windows_probe()
            return
        if wanted.startswith("inventory:"):
            inventory(wanted[len("inventory:"):].strip())
            return
        if wanted.startswith("probe:"):
            probe(wanted[len("probe:"):])
            return
        if wanted.startswith("repaint:"):
            # A full repaint on demand: the same thing a window resize does, so "does this clear it" needs no keyboard.
            before = _stamp()
            window.repaint()
            for _ in range(4):
                QApplication.processEvents()
            _finish({"stamp": before, "kind": "repaint", "done": True})
            print("capture-server: repaint -> done", flush=True)
            return
        if wanted.startswith("rhi:"):
            # Live proof that a QRhiWidget renders inside THIS window (plan-rve-video-preview-widget: P0 item 4). The
            # probe is created in the running window, renders a few frames, writes a readback PNG and is removed again.
            # `rhi:` (no argument) is enough; the answer is written into the usual JSON answer file.
            try:
                from src.ui.devtools.rhi_probe import probe as rhi_probe

                argument = wanted[len("rhi:"):].strip()
                hold_ms = int(argument) if argument.isdigit() else 0
                # Optional placement: "rhi:hold@x,y" puts the probe where a screenshot can judge compositing.
                place = None
                if "@" in argument:
                    hold_text, _, coordinates = argument.partition("@")
                    hold_ms = int(hold_text) if hold_text.isdigit() else 0
                    try:
                        x_text, _, y_text = coordinates.partition(",")
                        place = (int(x_text), int(y_text))
                    except (TypeError, ValueError):
                        place = None
                report = rhi_probe(window, out_dir=root, hold_ms=hold_ms, place=place)
            except Exception as exc:  # the experiment failing is a result, not a broken control channel
                report = {"error": f"{type(exc).__name__}: {exc}"}
            _finish({"stamp": _stamp(), "kind": "rhi", **report})
            print(f"capture-server: rhi -> {report}", flush=True)
            return
        if wanted.startswith("grab:"):
            # The whole branch is one function so a failure ANOTHER WAY answers with its reason: a verb that returns
            # without an answer leaves the client waiting (measured 2026-11-27: `grab:...@previewLabel` timed out with no
            # answer file and no log line at all, while `state:` kept answering - the channel was fine, the handler just
            # said nothing on a path nobody had wrapped).
            _finish(grab_answer(window, wanted[len("grab:"):].strip(), root))
            return
        if wanted.startswith("tooltip:"):
            # Hover a widget the way Qt does, without an X pointer: the same `QHelpEvent(QEvent.ToolTip)` the toolkit's
            # application-wide filter answers. A private Xvfb has no window manager and delivers no hover events at
            # all, so this is the only way to prove a tooltip on the live stand (measured 2026-12-07: a hover over the
            # rail produced zero ToolTip events, for the deck's cards AND for controls that had tooltips for weeks).
            from PySide6.QtCore import QEvent, QPoint
            from PySide6.QtGui import QHelpEvent
            # NOT `QApplication` bare: an import inside this function makes the name LOCAL to all of `handle`, and every
            # earlier branch that uses it (`page:`, `grab:`, `probe_at:` ...) then dies with UnboundLocalError - a verb
            # added at the bottom of the chain silently broke the ones above it (measured 2026-12-07: `page:proc` and
            # every other page switch answered "cannot access local variable 'QApplication'").
            from PySide6.QtWidgets import QApplication as _QApp, QWidget

            name = wanted[len("tooltip:"):].strip()
            target = window.findChild(QWidget, name) if name else None
            if target is None:
                _finish({"stamp": _stamp(), "kind": "tooltip", "error": f"no widget named {name!r}"})
                return
            point = target.rect().center()
            event = QHelpEvent(QEvent.Type.ToolTip, point, target.mapToGlobal(point))
            _QApp.sendEvent(target, event)
            parent = target.parent()
            _finish({"stamp": _stamp(), "kind": "tooltip", "target": name, "text": target.toolTip(),
                     "class": type(target).__name__, "visible": target.isVisible(),
                     "title": getattr(target, "_title", None),
                     "parent": type(parent).__name__ if parent is not None else None,
                     "parent_name": parent.objectName() if parent is not None else None,
                     "point": [target.mapToGlobal(point).x(), target.mapToGlobal(point).y()]})
            print(f"capture-server: tooltip on {name} (text={target.toolTip()!r})", flush=True)
            return
        if wanted.startswith("probe_at:"):
            from PySide6.QtCore import QPoint

            from src.ui.devtools import layout_audit

            try:
                gx, gy = (int(value) for value in wanted[len("probe_at:"):].strip().split(","))
            except ValueError:
                _finish({"stamp": _stamp(), "kind": "probe_at", "error": "expected x,y in global coordinates"})
                return
            lines = layout_audit.probe_at(window, QPoint(gx, gy))
            path = layout_audit.write_probe(window, control_root())
            _finish({"stamp": _stamp(), "kind": "probe_at", "lines": lines, "path": path,
                     "point": [gx, gy]})
            print(f"capture-server: probe_at ({gx},{gy}) -> {len(lines)} line(s)", flush=True)
            return
        if wanted.startswith("job:"):
            # Put one queue row into a given state so the row painter can be looked at without a render:
            # `job:<index>@<status>:<fraction>` e.g. `job:1@rendering:0.75`.
            spec = wanted[len("job:"):].strip()
            index_text, _, state_text = spec.partition("@")
            status, _, fraction_text = state_text.partition(":")
            jobs = window.renderQueue.getQueue()
            report = {"stamp": _stamp(), "kind": "job", "error": None, "index": index_text}
            try:
                index = int(index_text)
                job = jobs[index]
            except (ValueError, IndexError):
                report["error"] = "no such job"
                _finish(report)
                return
            service = queue_service(window)
            service.mark_rendering(job)
            if status == "done":
                service.mark_finished(job)
            elif fraction_text:
                service.update_progress(job, float(fraction_text))
            window.page_handles.queue.renderQueueListWidget.update()
            for _ in range(4):
                QApplication.processEvents()
            report["state"] = (job.state.status, job.state.progress)
            _finish(report)
            print(f"capture-server: job {index} -> {report['state']}", flush=True)
            return
        if wanted.startswith("audit:"):
            from src.ui.devtools import layout_audit

            lines = layout_audit.audit(window)
            path = layout_audit.write(window)
            _finish({"stamp": _stamp(), "kind": "audit", "lines": lines, "path": path})
            print(f"capture-server: audit -> {len(lines) - 3} finding(s), {path}", flush=True)
            return
        if wanted.startswith("where:"):
            where(wanted[len("where:"):])
            return
        if wanted.startswith("focus:"):
            # `focus:` - the widget that HAS the keyboard, with its ancestry. A keyboard walk is a sequence of these
            # (supervisor, 2026-12-04: "зашёл куда-то и не смог вернуться" needs "where am I" as a used answer).
            answer = focus_answer(window)
            _finish(answer)
            focus = answer.get("focus") or {}
            print(f"capture-server: focus -> {focus.get('name') or focus.get('class') or answer.get('error')}",
                  flush=True)
            return
        if wanted.startswith("page:"):
            # `page:proc|general|settings|download`: the page stack is switched by name, so a probe can reach a control
            # without guessing a menu button's coordinates.
            name = wanted[len("page:"):].strip().lower()
            call = {"home": "switchToHomePage", "proc": "switchToProcessingPage",
                    "settings": "switchToSettingsPage", "download": "switchToDownloadPage"}.get(name)
            if call is None or not hasattr(window, call):
                _finish({"stamp": _stamp(), "kind": "page", "page": name, "error": "unknown page"})
                return
            getattr(window, call)()
            QApplication.processEvents()
            _finish({"stamp": _stamp(), "kind": "page", "page": name, "shown": True})
            return
        if wanted.strip() == "state:preview":
            # The whole preview state in one read (plan P5). Its own branch, never a widget lookup: a widget named
            # `preview` would answer geometry where the diagnosis needs the session, the paint and the user.
            report = preview_state_answer(window)
            _finish(report)
            print(f"capture-server: state preview -> {report.get('error') or 'ok'}", flush=True)
            return
        if wanted.startswith("state:"):
            widget_state(wanted[len("state:"):])
            return
        if wanted.startswith("tail:"):
            tail_state()
            return
        if wanted.startswith("combo:"):
            combo_overlay(wanted[len("combo:"):])
            return
        if wanted.startswith("tab:"):
            tab(wanted[len("tab:"):])
            return
        if wanted.startswith("scale:"):
            scale(wanted[len("scale:"):])
            return
        if wanted.startswith("mode:"):
            set_view_mode(wanted[len("mode:"):].strip())
            return
        if wanted.startswith("input:"):
            load_input(wanted[len("input:"):].strip())
            return
        if wanted.startswith("hover:"):
            hover(wanted[len("hover:"):])
            return
        if wanted.startswith("scrollto:"):
            scroll_to(wanted[len("scrollto:"):].strip())
            return
        if wanted.startswith("toggle:"):
            toggle(wanted[len("toggle:"):].strip())
            return
        if wanted.startswith("click:"):
            click(wanted[len("click:"):])
            return
        if wanted.startswith("drag:"):
            drag(wanted[len("drag:"):])
            return
        if wanted.startswith("dragwidget:"):
            drag_widget(wanted[len("dragwidget:"):])
            return
        if wanted.startswith("wheel:"):
            wheel(wanted[len("wheel:"):])
            return
        if wanted.startswith("hold:"):
            hold(wanted[len("hold:"):])
            return
        if wanted.startswith("release:"):
            release(wanted[len("release:"):])
            return
        if wanted.strip() == "model:":
            pick_model()
            return
        if wanted.startswith("press:"):
            press_control(wanted[len("press:"):].strip())
            return
        if wanted.startswith("batch:"):
            load_batch(wanted[len("batch:"):].strip())
            return
        if wanted.strip() == "rows:":
            queue_rows()
            return
        if wanted.strip() == "queue:rows":
            queue_rows_snapshot()
            return
        if wanted.startswith("queue:show"):
            show_row(wanted[len("queue:show"):])
            return
        if wanted.startswith("queue:"):
            queue(wanted[len("queue:"):], request_id)
            return
        if wanted.startswith("start:"):
            start_job(wanted[len("start:"):].strip())
            return
        if wanted.startswith("select:"):
            select(wanted[len("select:"):])
            return
        if wanted.startswith("move:"):
            move(wanted[len("move:"):])
            return
        if wanted.startswith("canceljob:"):
            cancel_job(wanted[len("canceljob:"):])
            return
        if wanted.startswith("requeue:"):
            requeue_job(wanted[len("requeue:"):])
            return
        if wanted == "stack":
            # Every thread's Python stack, written next to the server's other answers. The render runs in a worker, and
            # a stuck first frame needs the call it is stuck IN, not an inference from a progress bar.
            import faulthandler

            path = os.path.join(root, "stacks.txt")
            with open(path, "w", encoding="utf-8") as handle:
                faulthandler.dump_traceback(file=handle, all_threads=True)
            _finish({"stamp": _stamp(), "kind": "stack", "path": path})
            return
        if wanted.startswith("render:"):
            render(wanted[len("render:"):].strip(), request_id)
            return
        if wanted.startswith("preview:"):
            preview(wanted[len("preview:"):].strip(), request_id)
            return
        error = page_request_error(wanted, by_name)
        if error is not None:
            # Never `capture("")`: an empty verb used to mean every page, so a request caught mid-write ran a
            # batch. A visible rejection bound to the request's id is the contract.
            _finish({"stamp": _stamp(), "kind": "error", "error": error})
            print(f"capture-server: rejected {wanted!r}: {error}", flush=True)
            return
        capture(wanted, request_id)

    def _finish(payload: dict) -> None:
        """Publish an answer for exactly one request. `done` is the mailbox every older caller reads; `answers/<id>.json`
        is the race-free one.

        One shared `done` file loses answers when two requests overlap: the waiter sees a payload of the wrong kind,
        deletes it, and then waits for an answer that was already consumed - which looks exactly like the app hanging
        (measured 2026-11-22: the user closed the app while a probe client sat on that wait). The request may carry an
        id as `verb#<id>`; the answer is then also written to `answers/<id>.json`, and a client that knows its id never
        reads anybody else's reply.

        The id comes from the payload first - a verb that answers from a timer binds it at dispatch - and only then from
        the handler on the stack (`_answering_id`). It is never taken from a shared "current request" slot: that is how
        a `queue:` answer was written into a `state:` probe's file (measured 2026-11-27). A payload that carries
        `request_id: None` explicitly (a legacy request with no id) keeps None: an explicit None is an answer too.
        """
        if "request_id" not in payload:
            payload["request_id"] = _answering_id(state)
        answers_dir = os.path.join(root, "answers")
        request_id = payload.get("request_id")
        if request_id:
            try:
                os.makedirs(answers_dir, exist_ok=True)
                target = os.path.join(answers_dir, f"{request_id}.json")
                with open(target + ".tmp", "w", encoding="utf-8") as answer_file:
                    json.dump(payload, answer_file)
                os.replace(target + ".tmp", target)
            except OSError:
                pass
        tmp = done_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as done_file:
            json.dump(payload, done_file)
        os.replace(tmp, done_path)

    def select_a_backend() -> None:
        """Prefer a backend that initialises in this runtime.

        The default is TensorRT, and its engine build blocks forever here (measured: the backend child sits in
        `futex_wait` at ~4 % CPU while the app waits on its stdout, ProcessTab.py:323). Torch/PyTorch runs.
        """
        combo = window.page_handles.general.backendComboBox
        if combo is None or not hasattr(combo, "count"):
            return
        for index in range(combo.count()):
            text = combo.itemText(index).lower()
            if "torch" in text and "tensorrt" not in text:
                if combo.currentIndex() != index:
                    combo.setCurrentIndex(index)
                return

    def select_a_model() -> None:
        """The app refuses to queue without one: "Please select at least one model!" (REAL-Video-Enhancer.py:537).

        The gate enables upscale and picks a model whose OWN scale is the one the GUI asks for (`upscaleScaleSpinBox`),
        not simply the first entry. The first entry here is a 4x SPAN, and a 2x request then ran it and downscaled its
        5760x4320 output: measured 668.7 ms/frame against 75.2 ms/frame for the installed 2x model on the same
        1440x1080 clip (8.9x, owner: "4x SPAN model использовал бы custom"). A model's scale is in its name (`2x...`).
        """
        import re as _re

        general = window.page_handles.general
        boxes = (general.interpolateCheckBox, general.upscaleCheckBox, general.deblurCheckBox,
                 general.denoiseCheckBox, general.decompressCheckBox)
        if any(box.isChecked() for box in boxes):
            return
        general.upscaleCheckBox.setChecked(True)
        combo = general.upscaleModelComboBox
        if combo.count() == 0:
            return
        if combo.currentIndex() >= 0:
            return
        wanted = None
        try:
            wanted = int(round(float(general.upscaleScaleSpinBox.value())))
        except Exception:
            pass
        best = 0
        if wanted and wanted >= 2:
            for index in range(combo.count()):
                match = _re.match(r"\s*(\d+)x", combo.itemText(index))
                if match and int(match.group(1)) == wanted:
                    best = index
                    break
        combo.setCurrentIndex(best)

    def render(video: str, request_id: str | None = None) -> None:
        """Queue and START a render through the same controls the user presses, and answer the JOB's outcome.

        Staged polling, not sleeps: the input field's `textChanged` runs `loadVideo`, which probes the file and can take
        seconds; pressing "Add to Render Queue" before that finishes leaves the queue empty (measured - the first
        version used a fixed 1.2 s delay and answered "the queue stayed empty").

        **`finished` is the job's, not the button's** (measured 2026-11-27, and the same defect `preview:` had on
        2026-11-25): the old rule was `startRenderButton.isEnabled() and started`, and `ProcessTab.RENDER_CONTROLS`
        keeps that button usable in `idle`, `running` AND `paused`, so a click that did nothing - or a job that had
        just begun - answered `finished: true` in 250-800 ms with no output and `harness/scripts/ui_render_gate.py`
        failed every real render. The verb now applies `PreviewWatch` (the one completion rule) over the queue item's
        own output path: FINISHED needs the backend child's exit plus its file or the app's completion, REFUSED is the
        app's own refusal, and a failed job answers its exit code.
        """
        stamp = _stamp()
        result = {"stamp": stamp, "kind": "render", "video": video, "backend": None, "queued": 0, "started": False,
                  "finished": False, "seconds": 0.0, "output": None, "error": None}
        # This verb answers from timers, seconds after the request: bind the answer's id HERE, from the argument the
        # dispatch handed over (never from a shared slot a later request would own by answer time).
        result["request_id"] = request_id
        started_at = time.time()
        watch: PreviewWatch | None = None
        seen_toasts: list[str] = []

        def output_of_last_item() -> str | None:
            queue = getattr(window.renderQueue, "queue", []) or []
            if not queue:
                return None
            item = queue[-1]
            for attr in ("output", "outputPath", "output_file", "out_path"):
                value = getattr(item, attr, None)
                if value:
                    return str(value)
            return None

        def remember_toasts() -> list[str]:
            for text in toast_texts(window):
                if text not in seen_toasts:
                    seen_toasts.append(text)
            return seen_toasts

        answered = False

        def finish(error: str | None = None) -> None:
            nonlocal answered
            if answered:
                return                                # one request, one answer: a second path must not overwrite it
            answered = True
            result["seconds"] = round(time.time() - started_at, 1)
            result["queued"] = len(getattr(window.renderQueue, "queue", []) or [])
            result["backend"] = backend_of()
            if result.get("output") is None:
                result["output"] = output_of_last_item()
            if result["output"] and os.path.exists(result["output"]):
                result["output_bytes"] = os.path.getsize(result["output"])
            if error:
                result["error"] = error
            _finish(result)
            print(f"capture-server: render {result}", flush=True)

        def backend_of() -> str | None:
            """Which backend the job actually runs on - the payload has to say, or a stall cannot be attributed."""
            combo = window.page_handles.general.backendComboBox
            if combo is not None and hasattr(combo, "currentText"):
                try:
                    text = combo.currentText()
                except Exception:
                    text = ""
                if text:
                    return str(text)
            return None

        def progress_sample() -> dict:
            """What the UI says about the job right now - a timeout without this cannot tell a slow model load from a
            frame loop that never advances, and the previous run's `finished: False` said only that."""
            bar = window.page_handles.proc.progressBar
            queue = getattr(window, "renderQueue", None)
            sample = {
                "bar": int(bar.value()),
                "bar_max": int(bar.maximum()),
                "queue": len(getattr(queue, "queue", []) or []) if queue is not None else None,
                "start_enabled": bool(window.page_handles.proc.startRenderButton.isEnabled()),
                "status": str(getattr(getattr(window, "processTab", None), "status", "") or ""),
                "backend": backend_of(),
            }
            return sample

        def wait_finish(ticks: int = 0) -> None:
            if ticks % 50 == 0:                  # one sample every 5 s, so 15 per minute of a long model load
                result.setdefault("trace", []).append({"t": round(time.time() - started_at, 1), **progress_sample()})
            remember_toasts()
            verdict, reason = watch.tick(window) if watch is not None else (
                PREVIEW_FAILED, "nothing was pressed: the queue stayed empty")
            if verdict == PREVIEW_FINISHED:
                result["finished"] = True
                finish()
                return
            if verdict == PREVIEW_REFUSED:
                # No child ever appeared and the glue stayed idle: the app refused the press, and its own toast is
                # the reason. `started` goes back to false because nothing ran - this is the answer that used to be
                # `finished: true` (the 250-800 ms lie).
                result["started"] = False
                why = "; ".join(remember_toasts()) or "no toast was shown"
                finish(f"the app refused the render: {why}")
                return
            if verdict == PREVIEW_FAILED:
                finish(reason or "the render failed")
                return
            QTimer.singleShot(100, lambda: wait_finish(ticks + 1))

        def press_start(ticks: int = 0) -> None:
            nonlocal watch
            if len(getattr(window.renderQueue, "queue", []) or []) > 0:
                # The same modal gate the dispatch applies, asked again HERE: this press is deferred, and the queue
                # row it renders is added by `press_add` above - so the dispatch could not see the output path yet.
                refusal = start_press_refusal(window, "start:render")
                if refusal is not None:
                    result["started"] = False
                    result["refused"] = refusal.get("refused")
                    result["output"] = refusal.get("output")
                    finish(refusal.get("error"))
                    return
                # The completion rule: the backend child's exit over the queue item's OWN output path (F1).
                watch = PreviewWatch(output_of_last_item() or "", time.monotonic(), timeout_s=RENDER_TIMEOUT_S,
                                     what="render")
                watch.previous_child = _preview_child(window)
                # The transport is a TOGGLE: a press while a job is running/paused calls pause/resume, never run().
                # Live 2026-11-27: after a failed backend the glue still said "running", the click reached
                # `pauseRender`, and the app raised AttributeError inside the slot (no paused buffer exists). Refuse,
                # and name the state, instead of pressing a button that means something else.
                transport = _preview_render_state(window)
                if transport not in (None, "idle"):
                    result["started"] = False
                    finish(f"the transport is not in its start state ({transport}): a press now would pause/resume "
                           f"the job that is still there. Press start:render after it ends.")
                    return
                result["started"] = True
                try:
                    window.page_handles.proc.startRenderButton.click()
                except Exception as exc:
                    result["started"] = False
                    finish(f"the press raised {type(exc).__name__}: {exc}")
                    return
                QTimer.singleShot(250, _guarded_step(finish, wait_finish))
                return
            if ticks > 100:                      # 100 * 100 ms = 10 s
                finish("the queue stayed empty after Add to Render Queue")
                return
            QTimer.singleShot(100, lambda: press_start(ticks + 1))

        def press_add() -> None:
            select_a_backend()
            select_a_model()
            # The Add button's slot is `addToRenderQueue`, which opens the modal when the output exists. A
            # control verb runs on the GUI thread: ask the window to decide instead. The typed refusal names the
            # file the dialog would have named, so answer with its own sentence and add nothing.
            refusal = add_to_queue(window)
            if refusal is not None:
                result["started"] = False
                result["refused"] = "overwrite"
                result["output"] = refusal.paths[0] if refusal.paths else None
                finish(refusal.message)
                return
            QTimer.singleShot(200, _guarded_step(finish, press_start))

        def wait_loaded(ticks: int = 0) -> None:
            loaded = bool(_video_info_text(window).strip()) or getattr(window, "videoLength", 1) != 1
            if loaded:
                press_add()
                return
            if ticks > 150:                      # 15 s
                press_add()                      # let the app refuse on its own terms; its error is the evidence
                return
            QTimer.singleShot(100, _guarded_step(finish, lambda: wait_loaded(ticks + 1)))

        window.page_handles.general.inputFileText.setText(video)
        QTimer.singleShot(300, _guarded_step(finish, wait_loaded))

    def preview(video: str, request_id: str | None = None) -> None:
        """START the preview render the Render Preview button starts (`RenderOptions.isPreview = True`).

        `render:` cannot reach the LMB compare: a plain render leaves the preview pane empty, so pressing LMB compares
        nothing (measured 2026-11-23: two root captures of the same tree while LMB was held were identical). The preview
        path lives only behind `renderPreviewBtn` -> `MainWindow.renderPreview`, and the control channel could not press
        a button by name - which left the whole preview surface outside the supervisor's instrument. This verb presses
        that button, then answers with the preview file and what the pane holds, so the LMB check has a loop.
        """
        from src.constants import TEMP_DOWNLOAD_PATH

        model_hint = None
        if "#model=" in video:
            video, _, model_hint = video.partition("#model=")
            model_hint = model_hint.strip() or None
        result = {"stamp": _stamp(), "kind": "preview", "video": video, "started": False, "finished": False,
                  "seconds": 0.0, "output": None, "pane": None, "output_bytes": None, "error": None,
                  "toasts": [], "model": None}
        # Bind the answer to THIS request now, from the argument the dispatch handed over: `_finish` publishes under
        # the id it carries, and the verb answers seconds later from a timer. Without this, a request that arrived
        # meanwhile claims the preview's answer and the caller sees a payload of the wrong kind (measured 2026-11-23:
        # `preview:` answered "widget not found", which belonged to a `state:` probe).
        result["request_id"] = request_id
        started_at = time.time()
        expected = os.path.join(TEMP_DOWNLOAD_PATH, f"{os.path.basename(video)}_preview.mkv")

        def pane_state() -> dict | None:
            pane = window.page_handles.proc.previewLabel
            if pane is None:
                return None
            frame = getattr(pane, "_frame", None)
            # A planes picture has no `_frame` (the YUV playback path): the pane's own `has_frame()` and the
            # descriptor's size are the truth, or the verb answers "no frame" over a picture that is on screen
            # (measured live 2026-11-25: the pane showed the YUV preview while the answer said has_frame=false).
            planes = getattr(pane, "_planes_size", None)
            present = bool(pane.has_frame()) if callable(getattr(pane, "has_frame", None)) else frame is not None
            size = None
            if frame is not None:
                size = [frame.width(), frame.height()]
            elif planes is not None:
                size = [int(planes[0]), int(planes[1])]
            return {"class": type(pane).__name__, "visible": bool(pane.isVisible()),
                    "has_frame": present,
                    "frame": size,
                    # (rendered, total, playhead, duration): the strip's two bases, so a live seek can be read
                    # from outside instead of guessed from a screenshot.
                    "progress": list(getattr(pane, "_progress", ()) or ())}

        def render_process():
            """The backend child lives on the ProcessTab: one reader for both verbs (`_preview_child`)."""
            return _preview_child(window)

        #: Toasts are transient (`timeout=1500`); a refusal may be answered after the spawn grace, so every poll
        #: remembers what the app said instead of reading only the (possibly expired) live set at the end. One reader
        #: (`toast_texts`), shared with `render:`.
        seen_toasts: list[str] = []

        def remember_toasts() -> list[str]:
            for text in toast_texts(window):
                if text not in seen_toasts:
                    seen_toasts.append(text)
            return seen_toasts

        def finish(error: str | None = None) -> None:
            result["seconds"] = round(time.time() - started_at, 1)
            for candidate in (expected, str(window.page_handles.general.outputFileText.text() or "")):
                if candidate and os.path.exists(candidate):
                    result["output"] = candidate
                    result["output_bytes"] = os.path.getsize(candidate)
                    break
            result["pane"] = pane_state()
            result["toasts"] = remember_toasts()
            if error:
                result["error"] = error
            _finish(result)
            print(f"capture-server: preview {result}", flush=True)

        #: The completion rule the verb applies - the backend child's exit, never the button's look. It is a
        #: module-level object so the offscreen test proves the very rule a live run obeys. It runs on the MONOTONIC
        #: clock (the wall clock jumps; a verdict must not), while `started_at` above stays the wall clock `seconds`
        #: is reported from. `render:` applies the SAME object; there is no second watcher.
        watch = PreviewWatch(expected, time.monotonic())

        def wait_finish() -> None:
            remember_toasts()
            verdict, reason = watch.tick(window)
            if verdict == PREVIEW_FINISHED:
                result["finished"] = True
                finish()
                return
            if verdict == PREVIEW_REFUSED:
                # The app's own words: a click that leaves no backend ever is a refusal, and nothing about it
                # reaches the app log - the toast is the answer.
                why = "; ".join(remember_toasts()) or "no toast was shown"
                finish(f"the app refused the preview: {why}")
                return
            if verdict == PREVIEW_FAILED:
                finish(reason or "the preview render failed")
                return
            QTimer.singleShot(100, wait_finish)

        def press_preview() -> None:
            select_a_backend()
            select_a_model()
            if model_hint:
                # `preview:<clip>#model=custom`: the model a measurement runs with is part of the measurement. The
                # same clip and resolution gave 75.2 ms/frame on a 2x Anime model and 621.6 ms/frame on a 2x
                # animation model (measured 2026-11-23) - an unnamed model makes every number unrepeatable.
                combo = window.page_handles.general.upscaleModelComboBox
                for index in range(combo.count()):
                    if model_hint.lower() in combo.itemText(index).lower():
                        combo.setCurrentIndex(index)
                        result["model"] = combo.itemText(index)
                        break
                else:
                    result["model_hint_missed"] = model_hint
            elif getattr(window.page_handles.general, "upscaleModelComboBox", None) is not None:
                result["model"] = window.page_handles.general.upscaleModelComboBox.currentText()
            # The button lives on the processing page and so does the pane: pressing it from another page would start a
            # render nobody can see (and make the strip unclickable for a live seek proof).
            try:
                window.switchToProcessingPage()
            except Exception:
                pass
            button = window.page_handles.proc.renderPreviewBtn
            if button is None:
                finish("no renderPreviewBtn on the window")
                return
            # A stale `renderProcess` from an earlier job is not THIS job's child: remember it, so an exit that
            # already happened cannot be read as this press finishing.
            watch.previous_child = render_process()
            result["started"] = True
            button.click()
            QTimer.singleShot(400, wait_finish)

        def wait_loaded(ticks: int = 0) -> None:
            loaded = bool(_video_info_text(window).strip())
            if loaded or ticks > 150:
                press_preview()
                return
            QTimer.singleShot(100, lambda: wait_loaded(ticks + 1))

        window.page_handles.general.inputFileText.setText(video)
        QTimer.singleShot(300, wait_loaded)

    def capture(wanted: str, request_id: str | None = None) -> None:
        """Photograph pages: a page list, `all`, or the empty verb. ALWAYS answers the request that asked.

        The verb used to write only the legacy `done` mailbox, so a client that published `requests/<id>` - the
        race-free form this file recommends - waited for `answers/<id>.json` that never existed while the PNGs were
        written (measured 2026-11-27: `done written: True | answers/cap1.json: False | photographed: ['nav1']`).
        `done` is still written (`ui_live.py shot` reads `stamp` and `pages` from it); the answer is the same payload
        bound to its id.
        """
        names = list(by_name) if wanted in {"", "all"} else [part.strip() for part in wanted.split(",") if part.strip()]
        unknown = [name for name in names if name not in by_name]
        for name in unknown:
            print(f"capture-server: no page named {name!r}", flush=True)
        names = [name for name in names if name in by_name]
        stamp = _stamp()
        out_dir = os.path.join(root, stamp)
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            by_name[name]()
            QApplication.processEvents()
            # Settle the page switch before the grab: one event pass is not enough right after the warm-up walk, and a
            # grab of the previous page under the requested file name is a silent wrong reading (measured twice).
            for _ in range(25):
                QApplication.processEvents()
                if page_capture.is_current(window, name):
                    break
                time.sleep(0.02)
            else:
                print(f"capture-server: {name} did not become current - the dump names a page it is not showing",
                      flush=True)
            page_capture.stabilise(window)
            pixmap = window.grab()
            pixmap.save(os.path.join(out_dir, f"{name}.png"))
            layout_dump.write_page(window, name, out_dir=out_dir)
            print(f"capture-server: {name} -> {out_dir}", flush=True)
        _finish({"stamp": stamp, "kind": "capture", "pages": names, "unknown": unknown, "dir": out_dir,
                 "request_id": request_id, "error": None if names else f"no page captured (asked for {wanted!r})"})

    if not always_on:
        # The walk belongs to the capture mode only. Scheduled unconditionally, it walked every page forty seconds
        # after a bare `=1` boot - under the user's hands, and over the `ready` file the flag had already written
        # (measured 2026-11-27 by the walk-contract test: "ready (no warm-up walk)" then "ready (1 pages)").
        QTimer.singleShot(delay, lambda: warm(0))
