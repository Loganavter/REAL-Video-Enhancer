"""`output_file_path` must hold ONE path - a file or a folder - and never two paths glued into one string.

Measured 2026-12-08: `settings.txt` read

    output_file_path,/tmp/rve/bd_sample20s.mkv/tmp/rve/live-queue-out/verb-queue.mkv

- the path of the LOADED clip followed by the path of an old output, with no boundary a path reader can see (the
record separator between them, `\\x1f`, is invisible in every readout that does not print a repr). What followed was a
chain, not one symptom: the old output's name was taken for a choice the user made, so the name stopped following the
options (no `_(n)` next to the file already on disk), the path pointed at an existing file, so every Add/Start asked
the overwrite question about a name nobody chose - and the modal parked the GUI, which is why the control channel's
`queue:`/`start:` answered nothing.

The writer was this module's own record: `_write_record` stored the input path VERBATIM beside the chosen path, so the
value WAS two paths, and `adopt_choice_input` is what turned an instrument's scratch path into a durable "choice" for
whatever input happened to be loaded. Three rules close it, and this file pins each:

1. **The value is one path plus an opaque tie.** `_write_record` stores `<token>\\x1f<path>` with the input
   percent-encoded behind `rve-in:`, so no second path can sit in the value and `stored_input` still answers the input.
2. **A value that is two paths is garbage.** `is_single_path` refuses the record separator inside a value and a FILE
   name in a non-final component (`a.mkv/b.mkv` - a file cannot contain anything). `_read_record` then answers "nothing
   stored": the name is re-derived (rule 5's `_(n)` included) and the garbage contributes neither a choice nor a
   directory. The pre-2026-12-09 record has exactly that shape, so an upgraded `settings.txt` gets its name back.
3. **A path is a file or a folder, decided once.** `directory_for` returns a FOLDER as the directory itself and a
   FILE's `dirname`; the old code applied `dirname` to both, which sent a picked folder's exports one level up.

Red-before (`harness/docs/CODE_PATTERNS.md` §9): restoring `os.path.dirname` in `directory_for` fails §3's folder
test; accepting the old record in `_read_record` fails §2's two tests; removing `is_single_path` from `_write_record`
fails §1's settings.txt test; removing the glued-field guard from `addToRenderQueue` fails the add test with the glued
string as the row's output.

Runs offscreen only: the window methods are the shipped source, extracted by AST and bound to a stand-in (the pattern
`test_output_path_owner.py` and `test_render_queue_add_during_run.py` use), and the user's record is exercised through
real `Settings` files in `tmp_path`.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace



from src.core import output_path

from test_output_path_owner import _Field, _settings, _window, _field_of  # noqa: E402

#: The exact pair measured on 2026-12-08: the loaded clip and the scratch output a control probe queued before it.
INPUT_FILE = "/tmp/rve/bd_sample20s.mkv"
OLD_OUTPUT = "/tmp/rve/live-queue-out/verb-queue.mkv"
GLUED = INPUT_FILE + OLD_OUTPUT


# --- 2. a value that is two paths is garbage, not a choice -----------------------------------------------------


def test_the_measured_record_is_two_paths_and_the_name_is_re_derived(tmp_path):
    """The pre-2026-12-09 record (`<input>\\x1f<path>`) is exactly two paths in one value: refuse it.

    The value the old build wrote is reconstructed here byte for byte. It must not be a choice (the old output's name
    was nobody's choice for this clip), it must not contribute a directory, and the derivation must answer the file
    already on disk with `_(n)` - the missing suffix was the first half of the report.
    """
    settings = _settings(tmp_path)
    folder = tmp_path / "exports"
    folder.mkdir()
    settings.writeSetting(output_path.KEY_DIRECTORY, str(folder))
    settings.writeSetting(output_path.KEY_PATH, INPUT_FILE + output_path.RECORD_SEPARATOR + OLD_OUTPUT)

    assert output_path.stored_path(settings) == ""
    assert output_path.stored_input(settings) is None
    assert output_path.is_choice_for(settings, INPUT_FILE) is False
    assert output_path.stored_directory(settings) == str(folder), "the garbage value supplied a directory"

    window = _window(tmp_path, field="", settings=settings)
    base = window.derivedOutputFile(INPUT_FILE, str(folder))
    Path(base).write_bytes(b"\0")

    shown = window.setDefaultOutputFile(INPUT_FILE, output_path.stored_directory(settings))

    assert shown == f"{base[: -len('.mkv')]}_(0).mkv", shown
    assert OLD_OUTPUT not in shown and "live-queue-out" not in shown
    assert _field_of(window).text() == shown


def test_a_bare_concatenation_is_not_a_path_and_names_no_directory(tmp_path):
    """The same two paths with no record at all (a caller that glued them): still not a path, still re-derived."""
    settings = _settings(tmp_path)
    folder = tmp_path / "out"
    folder.mkdir()
    settings.writeSetting(output_path.KEY_DIRECTORY, str(folder))
    settings.writeSetting(output_path.KEY_PATH, GLUED)

    assert output_path.is_single_path(GLUED) is False
    assert output_path.stored_path(settings) == ""
    assert output_path.directory_for(GLUED, "/fallback") == "/fallback"

    window = _window(tmp_path, field=GLUED, settings=settings)
    base = window.derivedOutputFile(INPUT_FILE, str(folder))
    Path(base).write_bytes(b"\0")

    shown = window.setDefaultOutputFile(INPUT_FILE, output_path.stored_directory(settings))

    assert shown.startswith(str(folder))
    assert shown == f"{base[: -len('.mkv')]}_(0).mkv", shown


def test_one_path_is_still_a_path_on_both_platform_spellings(tmp_path):
    """The predicate's floor: a file, a folder, a bare name and a Windows path are all ONE path (no false garbage)."""
    folder = tmp_path / "Videos.mkv-is-a-folder-name"
    folder.mkdir()
    for one in ("/videos/clip.mkv", str(folder), "clip.mkv", r"C:\videos\clip.mkv", "${HOME}/clip.mkv"):
        assert output_path.is_single_path(one) is True, one
    assert output_path.is_single_path("") is False
    assert output_path.is_single_path("/videos/a.mkv/b.mkv") is False
    assert output_path.is_single_path("/videos/a\na.mkv") is False


# --- 1. the record keeps ONE path, and the writer cannot put the glue back -------------------------------------


def test_a_stored_choice_is_one_path_plus_an_opaque_tie(tmp_path):
    """`settings.txt` carries the chosen PATH and a token, never two paths side by side.

    The token is what answers "chosen for which input" (`stored_input`), so the rule that a name belongs to one input
    survives; but it is not a path, so a reader (or the next detector) cannot mistake the value for a concatenation.
    """
    settings = _settings(tmp_path)
    stored = output_path.store_user_path(settings, "/mine/keep.mkv", INPUT_FILE)
    raw = settings.settings[output_path.KEY_PATH]

    assert stored == "/mine/keep.mkv"
    assert raw.startswith(output_path.RECORD_INPUT_PREFIX), raw
    assert raw.count(output_path.RECORD_SEPARATOR) == 1, raw
    token, _, path = raw.partition(output_path.RECORD_SEPARATOR)
    assert path == "/mine/keep.mkv"
    assert "/" not in token and "\\" not in token, f"the tie is a path again: {token}"
    assert output_path.stored_input(settings) == INPUT_FILE
    assert output_path.chosen_for(settings, INPUT_FILE) == "/mine/keep.mkv"
    assert output_path.chosen_for(settings, "/videos/other.mkv") == "", "the tie stopped naming its input"

    line = next(line for line in Path(settings.settingsFile).read_text(encoding="utf-8").splitlines()
                if line.startswith(f"{output_path.KEY_PATH},"))
    assert line.count("/") == path.count("/"), f"a second path reached settings.txt: {line}"
    assert INPUT_FILE not in line, "the input's path was stored verbatim beside the choice again"


def test_a_glued_value_is_never_written_to_settings_txt(tmp_path):
    """The writer's half of rule 7: hand it the concatenation and it stores nothing, instead of storing the glue."""
    settings = _settings(tmp_path)

    assert output_path.store_user_path(settings, GLUED) == ""
    assert settings.settings[output_path.KEY_PATH] == ""
    text = Path(settings.settingsFile).read_text(encoding="utf-8")
    assert INPUT_FILE not in text, "the glued input path reached settings.txt"
    assert "live-queue-out" not in text

    assert output_path.store_user_path(settings, INPUT_FILE + output_path.RECORD_SEPARATOR + OLD_OUTPUT) == ""
    assert settings.settings[output_path.KEY_PATH] == ""


def test_a_folder_is_a_directory_choice_and_the_name_is_derived_inside_it(tmp_path):
    """§3, both halves: a folder value IS the directory (not its parent), and it is not a file name.

    Before the fix `directory_for` applied `dirname` to everything, so a stored/typed folder sent the derived name one
    level UP - the exports landed beside the folder the user picked instead of in it.
    """
    folder = tmp_path / "picked"
    folder.mkdir()
    settings = _settings(tmp_path)
    output_path.store_user_path(settings, str(folder))

    assert output_path.stored_path(settings) == str(folder)
    assert output_path.stored_directory(settings) == str(folder)
    assert output_path.directory_for(str(folder), "/fallback") == str(folder)
    assert output_path.directory_for(os.path.join(str(folder), "clip.mkv"), "/fallback") == str(folder)

    window = _window(tmp_path, field=str(folder), settings=settings)
    shown = window.setDefaultOutputFile(INPUT_FILE, output_path.stored_directory(settings))

    assert os.path.dirname(shown) == str(folder), shown
    assert os.path.basename(shown) != os.path.basename(str(folder))
    assert shown.endswith(".mkv")


def test_a_file_value_is_used_as_it_is(tmp_path):
    """§3's other side: a stored FILE is the chosen name, shown unchanged for its input - and its dirname once."""
    settings = _settings(tmp_path)
    output_path.store_user_path(settings, "/mine/keep.mkv", INPUT_FILE)

    assert output_path.stored_path(settings) == "/mine/keep.mkv"
    assert output_path.chosen_for(settings, INPUT_FILE) == "/mine/keep.mkv"
    assert output_path.directory_for("/mine/keep.mkv", "/fallback") == "/mine"

    window = _window(tmp_path, field="", settings=settings)
    shown = window.setDefaultOutputFile(INPUT_FILE, "/fixed/Videos")

    assert shown == "/mine/keep.mkv"
    assert _field_of(window).text() == "/mine/keep.mkv"


# --- 3. the add: a glued field is re-derived before the overwrite question -------------------------------------


class _Queue:
    """`RenderQueue`'s two verbs the add uses."""

    def __init__(self) -> None:
        self.added: list = []

    def getQueue(self):  # noqa: N802 - Qt/repo spelling
        return list(self.added)

    def add(self, row) -> None:
        self.added.append(row)


def _add_window(tmp_path, *, field: str):
    """The shipped `addToRenderQueue` on a stand-in window; the add's own decisions are the subject."""
    from test_render_queue_add_during_run import _window_methods

    settings = _settings(tmp_path)
    window = _window(tmp_path, field=field, settings=settings)
    general = window.page_handles.general
    general.inputFileText = _Field(INPUT_FILE)
    queue = _Queue()
    asked: list[str] = []
    window.renderQueue = queue
    window.videoProbePending = None
    window.processTab = SimpleNamespace(
        askForOverwrite=lambda path: asked.append(path) or False,
        refreshQueueRows=lambda: None,
    )
    window.getCurrentRenderOptions = lambda: SimpleNamespace(
        inputFile=general.inputFileText.text(),
        outputPath=general.outputFileText.text(),
        overwrite_approved=False,
    )
    methods = _window_methods("addToRenderQueue", namespace={
        "os": os,
        "output_path_io": output_path,
        "NotificationOverlay": lambda *args, **kwargs: None,
    })
    window.addToRenderQueue = types.MethodType(methods["addToRenderQueue"], window)
    return window, queue, asked


def test_the_add_re_derives_a_glued_field_instead_of_queueing_it(tmp_path, monkeypatch):
    """The report's own add: a field carrying two paths must answer with the next free `_(n)`, without a question.

    A modal-free `would_ask_for_overwrite` stands in for the real predicate (it is `os.path.isfile`): the point is
    that neither the glued string nor an existing file is consulted, because the field is re-derived first.
    """
    process_tab = types.ModuleType("src.ui.tabs.ProcessTab")
    process_tab.would_ask_for_overwrite = lambda path: False
    # Mirrors ProcessTab.OVERWRITE_QUESTION (the page constant Wave 3's entry function now imports).
    process_tab.OVERWRITE_QUESTION = "Output files in render queue already exist, do you want to overwrite?"
    monkeypatch.setitem(sys.modules, "src.ui.tabs.ProcessTab", process_tab)

    folder = tmp_path / "exports"
    folder.mkdir()
    window, queue, asked = _add_window(tmp_path, field=GLUED)
    window.settings.writeSetting(output_path.KEY_DIRECTORY, str(folder))
    base = window.derivedOutputFile(INPUT_FILE, str(folder))
    Path(base).write_bytes(b"\0")

    window.addToRenderQueue()

    expected = f"{base[: -len('.mkv')]}_(0).mkv"
    assert _field_of(window).text() == expected, "the glued field was left in place"
    assert [row.outputPath for row in queue.added] == [expected]
    assert asked == [], f"the overwrite question was asked about a name nobody chose: {asked}"
    assert os.path.dirname(expected) == str(folder), "the derivation left the last export's folder"
    assert window.settings.settings[output_path.KEY_PATH] == ""
