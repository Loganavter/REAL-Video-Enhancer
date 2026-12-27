"""Q2: `QueueService` is the queue's command API - typed results, atomic batches, no modal.

Measured 2026-12-12: the add path decided the overwrite question itself (`addToRenderQueue` ->
`askForOverwrite` -> `toolkit_dialogs.confirm`), so every consumer of that path inherited a modal - a
control verb parked the GUI thread for 85 s+, and a consumer without a window had no way to command the
queue at all (`RenderQueue` had no typed answer for "this output exists").

worked_sibling: `start_render_job` (`src/ui/capture/capture_server.py`) - it already asks a non-modal
predicate first (`overwrite_prompt_path`) and refuses instead of clicking into the dialog. The service
lifts that shape to the queue: one predicate, one typed answer, the caller decides.

discriminator: call the add with an output that already exists and watch whether a dialog is entered.
Before Q2 the add path asked; after Q2 `QueueService.add(overwrite=False)` answers `OverwriteRequired`
and mutates nothing, and the AST gate below pins that no modal import/call can return to the three
modules that decide.

What this file pins:

* `add(overwrite=False)` / `add_many(overwrite=False)` on existing outputs return `OverwriteRequired`;
  the store rows and the files on disk are identical before and after;
* `add_many` refuses ATOMICALLY - every conflicting path in one answer, nothing written;
* `add` / `add_many` on fresh paths return `Added` with the rows' indices, and `overwrite=True` is the
  caller's recorded answer;
* `rows()` is a frozen snapshot of index/input/output/status/progress/error/fps/eta;
* the store's commands are reachable through the service;
* an AST gate forbids importing or calling `askForOverwrite`, `questionToOverride`,
  `toolkit_dialogs.confirm` or `QMessageBox` in `RenderQueue`, this service, and `capture_server`.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from src.ui.queue.service import Added, OverwriteRequired, QueueService, RowSnapshot
from src.render.RenderQueue import RenderQueue

ROOT = Path(__file__).resolve().parents[2]
MESSAGE = "the dialog's sentence, injected"


class _Job:
    """One queued row at the attribute surface the store and the service read."""

    def __init__(self, name: str, output: str) -> None:
        self.inputFile = name
        self.outputPath = output
        self.videoFrameCount = 120
        self.videoFps = 24
        self.state = None


class _View:
    """The store's selection protocol without Qt."""

    def __init__(self) -> None:
        self.selected: list[int] = []

    def selected_rows(self) -> list[int]:
        return list(self.selected)

    def apply(self, names, selection=None, current=None) -> None:
        pass


def _service(store=None) -> QueueService:
    return QueueService(store if store is not None else RenderQueue(),
                        exists=os.path.isfile, message=MESSAGE)


def test_constructing_without_the_injected_page_policy_is_a_type_error():
    with pytest.raises(TypeError):
        QueueService(RenderQueue())
    with pytest.raises(TypeError):
        QueueService(RenderQueue(), exists=lambda path: False)
    with pytest.raises(TypeError):
        QueueService(RenderQueue(), message=MESSAGE)


def test_the_message_may_be_a_callable_resolved_per_refusal(tmp_path):
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    calls = []
    service = QueueService(RenderQueue(), exists=os.path.isfile,
                           message=lambda: calls.append(1) or MESSAGE)

    result = service.add("/in/clip.mp4", str(existing))

    assert isinstance(result, OverwriteRequired)
    assert result.message == MESSAGE
    assert calls == [1]


def _tree_signature(folder: Path):
    """Every file under `folder`: name, size, mtime and bytes - the "disk did not move" evidence."""
    return sorted((p.relative_to(folder).as_posix(), p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
                  for p in folder.rglob("*") if p.is_file())


# --- 1. one add: typed refusal, no mutation, no disk write ------------------------------------------


def test_add_with_a_fresh_output_appends_one_row(tmp_path):
    service = _service()
    output = str(tmp_path / "fresh.mkv")

    result = service.add("/in/clip.mp4", output)

    assert result == Added(indices=(0,))
    rows = service.rows()
    assert [(row.input, row.output, row.status) for row in rows] == [("/in/clip.mp4", output, "pending")]
    assert not os.path.exists(output), "queueing a new render must never create its output file"


def test_add_refuses_an_existing_output_and_touches_nothing(tmp_path):
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    before = _tree_signature(tmp_path)
    store = RenderQueue()
    service = _service(store)

    result = service.add("/in/clip.mp4", str(existing))

    assert isinstance(result, OverwriteRequired)
    assert result.paths == (str(existing),)
    assert result.message == MESSAGE, "the refusal carries the caller's (the dialog's) own sentence"
    assert store.getQueue() == [], "a refused add must not touch the store"
    assert _tree_signature(tmp_path) == before, "a refused add must not touch the disk"


def test_add_with_overwrite_true_is_the_recorded_yes(tmp_path):
    existing = tmp_path / "out.mkv"
    existing.write_bytes(b"old render")
    service = _service()

    result = service.add("/in/clip.mp4", str(existing), overwrite=True)

    assert result == Added(indices=(0,))
    assert [row.output for row in service.rows()] == [str(existing)]
    assert existing.read_bytes() == b"old render", "the service adds a row, it never writes the output"


# --- 2. the batch is atomic -------------------------------------------------------------------------


def test_add_many_refuses_the_whole_batch_and_names_every_conflict(tmp_path):
    first = tmp_path / "a.mkv"
    second = tmp_path / "b.mkv"
    first.write_bytes(b"old a")
    second.write_bytes(b"old b")
    before = _tree_signature(tmp_path)
    store = RenderQueue()
    service = _service(store)

    result = service.add_many([
        ("/in/a.mp4", str(first)),
        ("/in/fresh.mp4", str(tmp_path / "fresh.mkv")),
        ("/in/b.mp4", str(second)),
    ])

    assert isinstance(result, OverwriteRequired)
    assert result.paths == (str(first), str(second)), "every conflicting output, in the batch's order"
    assert store.getQueue() == [], "an atomic refusal must not add the one fresh row either"
    assert _tree_signature(tmp_path) == before, "an atomic refusal must not touch the disk"


def test_add_many_on_fresh_paths_is_one_ordered_write(tmp_path):
    service = _service()
    a, b = str(tmp_path / "a.mkv"), str(tmp_path / "b.mkv")

    result = service.add_many([("/in/a.mp4", a), ("/in/b.mp4", b)])

    assert result == Added(indices=(0, 1))
    assert [(row.index, row.input, row.output) for row in service.rows()] == [
        (0, "/in/a.mp4", a), (1, "/in/b.mp4", b)]
    assert not os.path.exists(a) and not os.path.exists(b)


def test_add_many_can_take_the_pages_already_built_rows(tmp_path):
    """The app's batch has already asked per row: it hands the rows over approved, in one write."""
    store = RenderQueue()
    service = _service(store)
    rows = [_Job("a.mp4", str(tmp_path / "a.mkv")), _Job("b.mp4", str(tmp_path / "b.mkv"))]

    result = service.add_many(rows, overwrite=True)

    assert result == Added(indices=(0, 1))
    assert [row.inputFile for row in store.getQueue()] == ["a.mp4", "b.mp4"]


def test_an_empty_batch_is_added_nothing(tmp_path):
    service = _service()
    assert service.add_many([]) == Added(indices=())
    assert service.add_many([None, 1]) == Added(indices=()), "the store's refusal sentinel is not a row"


# --- 3. the snapshot --------------------------------------------------------------------------------


def test_rows_is_a_frozen_snapshot_of_the_live_job_state(tmp_path):
    store = RenderQueue()
    service = _service(store)
    service.add("/in/a.mp4", str(tmp_path / "a.mkv"))
    service.add("/in/b.mp4", str(tmp_path / "b.mkv"))

    taken = service.take_next_pending()
    service.update_progress(taken, 0.5, fps=30.0, eta_seconds=12.0)

    first, second = service.rows()
    assert isinstance(first, RowSnapshot)
    with pytest.raises(AttributeError):
        first.status = "done"            # frozen: a reader cannot mutate the queue through a snapshot
    assert (first.index, first.input, first.output, first.status) == (0, "/in/a.mp4", str(tmp_path / "a.mkv"),
                                                                     "rendering")
    assert first.progress == 0.5 and first.fps == 30.0 and first.eta == 12.0
    assert (second.index, second.status, second.progress) == (1, "pending", None)
    assert isinstance(service.rows(), tuple)


def test_rows_carries_the_error_of_a_failed_job(tmp_path):
    service = _service()
    service.add("/in/a.mp4", str(tmp_path / "a.mkv"))
    taken = service.take_next_pending()

    service.mark_finished(taken, ok=False, error="backend exited 1")

    assert service.rows()[0].status == "failed"
    assert service.rows()[0].error == "backend exited 1"


# --- 4. the store's commands are reachable through the service --------------------------------------


def test_the_selection_commands_and_the_render_pass_go_through_the_service(tmp_path):
    view = _View()
    store = RenderQueue(view)
    service = _service(store)
    service.add("/in/a.mp4", str(tmp_path / "a.mkv"))
    service.add("/in/b.mp4", str(tmp_path / "b.mkv"))

    taken = service.take_next_pending()
    assert taken is not None and taken.state.status == "rendering"
    service.mark_finished(taken, ok=True)
    assert service.rows()[0].status == "done"

    view.selected = [1]
    service.cancel()
    assert service.rows()[1].status == "cancelled"
    view.selected = [1]
    assert service.requeue() == 1
    assert service.rows()[1].status == "pending"
    assert service.move("up") is True
    view.selected = [0]
    assert service.remove() == 1
    assert [row.input for row in service.rows()] == ["/in/a.mp4"]


# --- 5. no modal may return to the modules that decide ----------------------------------------------


#: The dialog's entry points. A module named below may name one in a docstring/string, but may not import
#: it or call it: importing this file under a window-less interpreter must be enough to know.
FORBIDDEN_CALLS = {"askForOverwrite", "questionToOverride"}
MODULES = (ROOT / "src/render/RenderQueue.py",
           ROOT / "src/ui/queue/service.py",
           ROOT / "src/ui/capture/capture_server.py")


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                name = alias.name
                if name == "QMessageBox":
                    problems.append(f"{path.name}:{node.lineno} imports QMessageBox")
                if name in FORBIDDEN_CALLS:
                    problems.append(f"{path.name}:{node.lineno} imports {name}")
                if name == "confirm" and module.endswith("toolkit_dialogs"):
                    problems.append(f"{path.name}:{node.lineno} imports toolkit_dialogs.confirm")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "QMessageBox" or alias.name.endswith(".QMessageBox"):
                    problems.append(f"{path.name}:{node.lineno} imports QMessageBox")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_CALLS:
                problems.append(f"{path.name}:{node.lineno} calls {func.attr}()")
            if (isinstance(func, ast.Attribute) and func.attr == "confirm"
                    and isinstance(func.value, ast.Attribute) and func.value.attr == "toolkit_dialogs"):
                problems.append(f"{path.name}:{node.lineno} calls toolkit_dialogs.confirm()")
        elif isinstance(node, ast.Name) and node.id == "QMessageBox":
            problems.append(f"{path.name}:{node.lineno} uses QMessageBox")
    return problems


def test_no_modal_import_or_call_in_the_deciders():
    problems = [problem for path in MODULES for problem in _violations(path)]
    assert not problems, "a modal is reachable from the queue's deciding modules:\n" + "\n".join(problems)


def test_the_modules_that_decide_stay_qt_free_at_import():
    """The service must import under an interpreter with no widget: it is the queue's window-less API."""
    import subprocess
    import sys

    code = ("import sys; import src.ui.queue.service; "
            "bad = [name for name in sys.modules if name == 'PySide6' or name.startswith('PySide6.')]; "
            "sys.exit(1 if bad else 0)")
    completed = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr or "importing the service loaded PySide6"


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    """Every import target of `path`, with relative imports resolved from `src.ui.queue.service`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[int, str]] = []
    package = ["src", "ui", "queue"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                up = node.level - 1
                if up <= len(package):
                    parts = package[: len(package) - up] + (module.split(".") if module else [])
                    module = ".".join(parts)
            found.append((node.lineno, module))
    return found


def test_the_service_imports_no_src_ui_module_and_has_no_page_policy_fallback():
    """The page policy is injected: the service never imports ProcessTab or any other `src.ui` module."""
    source_path = ROOT / "src/ui/queue/service.py"
    modules = _imported_modules(source_path)
    ui_modules = [f"line {line}: {module}" for line, module in modules
                  if module == "src.ui" or module.startswith("src.ui.")
                  or module == "ui" or module.startswith("ui.")]
    assert not ui_modules, f"service.py imports UI modules: {ui_modules}"
    page_imports = [f"line {line}: {module}" for line, module in modules if "ProcessTab" in module]
    assert not page_imports, f"service.py imports the page: {page_imports}"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "_default_message" not in defined and "_default_exists" not in defined, (
        "the service may not carry a page-policy fallback; callers inject exists/message")
