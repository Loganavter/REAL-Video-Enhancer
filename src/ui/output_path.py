"""The output path's only owner: one string, one writer, one place to change it.

Owner report (2026-11-26): *two places set the output folder, and the hidden one always wipes the choice made last
session.* Measured on the tree before this module:

* the General page's `outputFileText` held a full PATH and was **not persisted at all**;
* the Encoder page's `output_folder_location` held a DIRECTORY, persisted under that key (default: the platform's
  Videos folder);
* `MainWindow.updateVideoGUIDetails` - the handler for every option checkbox - called `setDefaultOutputFile`, whose last
  statement was `outputFileText.setText(...)`. So every option change regenerated the path over whatever the user had
  chosen, and a hand-typed path was gone after a restart because nothing had saved it.

The rules this module enforces:

1. **One string.** The path the field shows and the path a render writes to are the same value - the field's text.
   `show_path` is the only function in the tree that writes that field.
2. **A choice wins for the input it was made for, and only for that input.** Owner report (2026-12-02): *no
   restoration stage is ticked and the field still says `drunet`; and the name is always the one that already exists
   in the folder.* Measured cause: `output_file_path` carried a path the app had DERIVED in a session whose stages
   differed (and which a render then wrote), and every guard here read "the key is non-empty" as "the user chose it",
   so the name froze - the stage tags, the scale and the size stopped following the options, and the file already on
   disk became the default. `apply_default` now asks `chosen_for(settings, input_file)` (which the value itself
   answers - see rule 6) and derives whenever the answer is not this input's own choice.
3. **An explicit choice may replace it.** The Select Output Folder button is the user speaking, so it may replace even
   a user's path (`apply_chosen`); it then hands the file NAME back to the derivation, because naming a file is a
   choice the app makes from the options, while naming a DIRECTORY is the choice the user just made.
4. **The directory is the LAST EXPORT FOLDER.** The Encoder page's "Output folder directory" row is gone (owner,
   2026-12-02): the directory a new export defaults to is where the last export went, written by `record_export`
   when a job ends. A stored path's own directory still wins for its input - including a record this module no longer
   trusts as a name (rule 6) - so an upgraded installation keeps its folder while its file NAME is derived again.
5. **An existing file never renames anything.** `derive` answers the collision with its own `_(n)` suffix, MONOTONIC
   past the highest one on disk; a path the app derived is re-derived before it is queued rather than shown again.
6. **The value records WHO the choice was made for.** A stored path is trusted only when it names the input it was
   chosen for: `store_user_path` writes `<input>\x1f<path>`, an untied choice (a caller that does not name an input)
   writes `\x1f<path>`, and a value with no record at all is a path from a build that stored DERIVED names here -
   source unknown, so not a choice, so the name is derived. The record lives in this key's own value because the key
   is the ONE thing this module owns (`allowedSettings["output_file_path"] = "ANY"`): the store treats it as an opaque
   string, a hand-edited bare path degrades to rule 6's third case, and no second key is needed.

The keys are `output_file_path` (the choice record; empty means "derive one") and `output_folder_location` (the
LAST EXPORT FOLDER - the directory fallback, maintained by `record_export`, never edited by a control). `harness/tests/test_output_path_owner.py` pins each rule above, red before the change.

Qt-free on purpose: the rules are string arithmetic over a settings dict, so they are testable without a window, and
the window, the settings tab and the field all read the same functions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Sequence

#: The path the user chose, persisted. Empty is the honest "nothing chosen yet": the default is then derived from the
#: input file and the options, and is never written here. The value is a RECORD - `[<input>]<US><path>` - see
#: `_read_record`; a path alone is a value from a build that did not record its source.
KEY_PATH = "output_file_path"

#: ASCII `US` (unit separator). It cannot occur in a file name on any platform, so it is the one unambiguous boundary
#: between the record's two facts - and a hand-edited bare path simply does not carry it.
RECORD_SEPARATOR = "\x1f"

#: The directory, persisted since before this change. Now a FALLBACK for a user with no stored path - it is what keeps
#: an existing installation's output folder after the upgrade.
KEY_DIRECTORY = "output_folder_location"

#: What a batch render's file name placeholder has always been (`{MULTIPLE_FILES}` in the input field).
MULTI_FILE_NAME = " { FILE_NAME } "


@dataclass(frozen=True)
class Derivation:
    """Everything a default output path is derived from, handed over as data.

    The window fills this from its widgets (that is wiring); the arithmetic - and the rule that decides whether it may
    replace what the field shows - is this module's.
    """

    input_file: str
    directory: str
    #: `_<model display name>` per enabled stage, in the order the file name has always carried them.
    tags: Sequence[str]
    container: str
    fps: float
    width: int
    height: int


def is_multi_file(input_file: str) -> bool:
    """The batch input field carries a placeholder, not a path."""
    return (input_file or "").strip().replace(" ", "") == "{MULTIPLE_FILES}"


def _read_record(settings) -> tuple[str | None, str]:
    """`(the input the value was written for, the path it carries)`.

    `None` for the input means the value carries NO record - a path written before 2026-12-02, when a derived name was
    stored here as if it were a choice. The path is still returned (its directory is the user's folder, rule 4), but it
    cannot answer "chosen for this input", so rule 2 derives.
    """
    raw = str(settings.settings.get(KEY_PATH, "") or "")
    if RECORD_SEPARATOR not in raw:
        return None, raw.strip()
    source, _, path = raw.partition(RECORD_SEPARATOR)
    return source.strip(), path.strip()


def _write_record(settings, input_file: str, path: str) -> None:
    """Store `path` as a choice made for `input_file` ("" = the caller named no input: an untied choice)."""
    text = (path or "").strip()
    settings.writeSetting(
        KEY_PATH, f"{(input_file or '').strip()}{RECORD_SEPARATOR}{text}" if text else ""
    )


def _same_input(left: str, right: str) -> bool:
    """Two spellings of one input: `derive` has always keyed on the string the field carries, so compare paths."""
    return os.path.normcase(os.path.normpath((left or "").strip())) == os.path.normcase(
        os.path.normpath((right or "").strip())
    )


def stored_path(settings) -> str:
    """The path the user chose, or `""`. Also the answer to "is anything stored?" - not to "may it be shown?"."""
    return _read_record(settings)[1]


def stored_input(settings) -> str | None:
    """The input the stored path was chosen for.

    `None` = the value carries no record (written by a build that stored derived names here), `""` = the app stored
    the path without naming an input, otherwise the input path itself.
    """
    return _read_record(settings)[0]


def user_set(settings) -> bool:
    """Whether ANY path is stored - the fact, not the permission to show it (that is `chosen_for`)."""
    return bool(stored_path(settings))


def chosen_for(settings, input_file: str) -> str:
    """The stored path when it is the user's own choice FOR THIS INPUT, else `""` (the caller derives).

    The three answers rule 2 needs: a path with no record is not proven to be a choice (it may be a derived name this
    very module wrote before the record existed) so it is refused; a path stored without an input is an explicit choice
    the store could not tie to one, so it stands; a path recorded for another input names a file that belongs to that
    input, so this one gets its own name derived.
    """
    source, path = _read_record(settings)
    if not path or source is None:
        return ""
    if not source:
        return path
    return path if _same_input(source, input_file) else ""


def is_choice_for(settings, input_file: str) -> bool:
    """`chosen_for` as a yes/no - the guard every "is this path still the user's?" caller asks."""
    return bool(chosen_for(settings, input_file))


def store_user_path(settings, path: str, input_file: str = "") -> str:
    """Persist a path the user chose (an empty string hands the name back to the derivation).

    `input_file` is the input the choice belongs to. A caller that cannot name one (the control channel's queue hook,
    a test) leaves it empty: an untied choice is still a choice, and `apply_default` shows it for any input.
    """
    text = (path or "").strip()
    _write_record(settings, input_file, text)
    return text


def adopt_choice_input(settings, input_file: str, field: str = "") -> str | None:
    """Tie an untied choice to the input it is being shown for - once, when the field proves it is that choice.

    Typing cannot name an input (`src/ui/SettingsTab.py`'s `textEdited` handler sees text only), so a hand-typed path
    is stored untied and would otherwise follow every video. The window calls this on the one path it owns both
    halves of: an untied record whose path is exactly what the field shows becomes this input's choice; the next
    video then gets its own name derived (rule 2) instead of inheriting this one. A record with no source at all and a
    record already naming an input are both left alone - the first is not a proven choice, the second is not this
    function's to change.
    """
    source, path = _read_record(settings)
    if source is None or source or not path:
        return source
    text = (input_file or "").strip()
    if not text or (field or "").strip() != path:
        return source
    _write_record(settings, text, path)
    return text


def store_directory(settings, folder: str) -> str:
    """Persist the DIRECTORY fallback - only an explicit "use this folder" action does this."""
    folder = (folder or "").strip()
    settings.writeSetting(KEY_DIRECTORY, folder)
    return folder


def record_export(settings, path: str) -> str:
    """The LAST EXPORT FOLDER: where the newest export wrote.

    The owner's rule (2026-12-02): the Encoder page's "Output folder directory" row is gone, and a new export
    defaults to the folder the LAST export went to - not to a setting a person maintains by hand. Only a real
    export records this (a preview writes into `temp/` and must not move the user's folder), and an empty path
    changes nothing.
    """
    folder = os.path.dirname((path or "").strip())
    if folder:
        settings.writeSetting(KEY_DIRECTORY, folder)
    return folder


def stored_directory(settings, home: str | None = None) -> str:
    """The directory a render goes into when nothing else names one: the stored path's, else the last export's.

    The middle term is the LAST EXPORT FOLDER (`record_export` writes it when an export finishes), and it is also
    the migration: a `settings.txt` written before `output_file_path` existed carries its folder there, so a
    returning user's folder does not vanish.
    """
    folder = os.path.dirname(stored_path(settings))
    if folder:
        return folder
    legacy = str(settings.settings.get(KEY_DIRECTORY, "") or "").strip()
    return legacy or (home or os.path.expanduser("~"))


def directory_for(path: str, fallback: str) -> str:
    """The directory `path` writes into; `fallback` when it does not name one (an empty field, a bare name)."""
    return os.path.dirname((path or "").strip()) or fallback


def derive(derivation: Derivation, exists: Callable[[str], bool] = os.path.isfile) -> str:
    """The default path for one input: `<name>_<models>_<fps>fps_<wxh>.<container>`, made unique with `_(n)`.

    Byte-identical to what `MainWindow.setDefaultOutputFile` built before the move (same tags, same order, same
    `round(..., 0)` fps form, same collision loop) - a render's file name is not this change's subject.
    """
    source = MULTI_FILE_NAME if is_multi_file(derivation.input_file) else derivation.input_file
    name = os.path.splitext(os.path.basename(source))[0] + "".join(derivation.tags)
    base = f"{name}_{round(derivation.fps, 0)}fps_{derivation.width}x{derivation.height}"
    candidate = os.path.join(derivation.directory, f"{base}.{derivation.container}")
    if not exists(candidate):
        return candidate
    # The suffix is MONOTONIC: the next name continues past the highest `_(n)` already on disk, instead of filling the
    # first gap. Filling gaps looked like "the app forgot", and it made a second run write `_(0)` while `_(2)` sat
    # next to it (owner, 2026-11-28: "почему он не умеет циферку в скобочках сам менять на незанятую" - the `(2)` in
    # the name he quoted belongs to the MODEL file, while the app's own counter is the trailing `_(n)`).
    iteration = _next_suffix(os.path.dirname(candidate), os.path.basename(candidate), base, derivation.container)
    candidate = os.path.join(derivation.directory, f"{base}_({iteration}).{derivation.container}")
    while exists(candidate):
        iteration += 1
        candidate = os.path.join(derivation.directory, f"{base}_({iteration}).{derivation.container}")
    return candidate


def _next_suffix(directory: str, name: str, base: str, container: str) -> int:
    """One past the highest `_(n)` this derivation already used in `directory` (0 when there is none).

    Reads the folder once: the alternative - probing `_(0)`, `_(1)`, ... - answers a gap, which reads as a forgotten
    counter. A folder that cannot be listed falls back to the probing loop's start, never raises.
    """
    prefix, suffix = f"{base}_(", f").{container}"
    highest = -1
    try:
        for entry in os.listdir(directory or "."):
            if entry.startswith(prefix) and entry.endswith(suffix):
                digits = entry[len(prefix):-len(suffix)]
                if digits.isdigit():
                    highest = max(highest, int(digits))
    except OSError:
        return 0
    return highest + 1


def show_path(general, path: str) -> None:
    """Write the path field - the ONLY writer of `outputFileText`'s text in the tree.

    `general` is the General page's handle group; the field is the one widget this module touches.
    """
    general.outputFileText.setText(path)


def apply_default(general, derivation: Derivation, settings) -> str:
    """Show the path this input should render to, and return it.

    The rule the owner asked for (2026-12-02): the field follows the options for every input whose name the app
    derived, and a hand-chosen path survives while it is that choice FOR THIS INPUT. A stored path with no record, or
    one recorded for another input, is refused (`chosen_for`) - which is what makes the name stop encoding a stage set
    from a previous session and stop being the file already in the folder (its collision answer is `_(n)`, in `derive`).
    """
    field = str(general.outputFileText.text() or "").strip()
    chosen = chosen_for(settings, derivation.input_file)
    if chosen:
        if chosen != field:
            show_path(general, chosen)
        return chosen
    path = derive(derivation)
    show_path(general, path)
    return path


def apply_chosen(general, derivation: Derivation, settings) -> str:
    """An explicit "use this directory": persist it, replace the path, and derive the NAME in it.

    Allowed to overwrite a user's path - the user just asked. The FILE NAME is not persisted: it is derived from the
    input and the options, so the next option change re-derives it in the directory the user chose.
    """
    store_directory(settings, derivation.directory)
    store_user_path(settings, "")
    path = derive(derivation)
    show_path(general, path)
    return path


def reset_path(general, settings) -> None:
    """The settings were reset: the path goes back to the empty field and to the derivation."""
    store_user_path(settings, "")
    show_path(general, "")


