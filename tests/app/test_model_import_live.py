"""An imported model reaches every list without an application restart.

User report (2026-12-04): *whoever is on the model work should also make adding a model not require an app restart.*

Measured shape at this base: the model lists are filled ONCE, from `src/models/ModelHandler.py` (`getModels` hands out the
module-level tables), so an import wrote the file and the entry only appeared after the next launch. The row itself
even said so ("Please restart the app for the changes to take effect").

What this pins, in the order the acceptance names it:

1. ONE re-scan owns "read the models tree again" (`ModelHandler.rescanCustomModels`), it publishes into the SAME
   table objects every caller already holds, and no page or glue lists the tree itself;
2. after an import the open card's combo holds the new model exactly once, the previous selection survives when the
   new catalogue still has it, and the new model is what `getCurrentRenderOptions` reads when the render is built
   (the method's own body, extracted by AST and bound to a stand-in window - the device
   `test_output_path_owner.py` and `test_render_queue_add_during_run.py` use);
3. a failed or duplicate import leaves every list byte-identical (no rebuild, no duplicate entry);
4. the refresh's cost on a large tree is measured here and reported in `DONE.md`.

Nothing here touches the real models directory: the scan takes a root, and the glue's refresh path is pointed at a
`tmp_path` tree by monkeypatching the module constant.

Runs offscreen only. The live window (the card's look at 1.5/2.0 and a real file dialog) is `LIVE-PROOF WANTED`.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

ROOT = Path(__file__).resolve().parents[2]

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
if "cpuinfo" not in sys.modules:
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *a, **k: {"brand_raw": "unknown"}
    sys.modules["cpuinfo"] = _cpuinfo
if "pypresence" not in sys.modules:
    sys.modules["pypresence"] = types.ModuleType("pypresence")
    sys.modules["pypresence"].Presence = object  # type: ignore[attr-defined]

from src.models import ModelHandler  # noqa: E402
from src.ui import model_catalogue as ModelView  # noqa: E402
from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.ui.pages.general_settings import GeneralSettingsPage  # noqa: E402

#: The backend token `getModels` splits (`backend.split(" ")[0]`); the real combo's text is this plus a suffix.
BACKEND = "pytorch (cuda)"

#: The imported model's name. A `.pth` file, so the scan files it as a PyTorch upscale model (and, as always, a
#: TensorRT one too - both tables take the custom set).
IMPORTED = "my_upscale_4x.pth"


# --- the smallest stand-ins the shipped methods touch ------------------------------------------------------------


class _Parent:
    """The window as the glue uses it: one import dialog's result, and one repaint entry."""

    def __init__(self) -> None:
        self.imported: list[str] = []
        self.details_updates = 0

    def importCustomModel(self, format: str) -> None:  # noqa: N802 - the window's spelling
        self.imported.append(format)

    def updateVideoGUIDetails(self) -> None:  # noqa: N802
        self.details_updates += 1


class _Glue:
    """The shipped `ProcessTab` methods, bound to a stand-in - not a re-implementation of them."""

    populateModels = ProcessTab.populateModels
    prefer_scale_matched_model = ProcessTab.prefer_scale_matched_model
    refreshModels = ProcessTab.refreshModels
    _after_models_rescanned = ProcessTab._after_models_rescanned
    _importCustomModel = ProcessTab._importCustomModel


# --- fixtures ----------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def catalogue():
    """Put the live catalogue back after a test: the tables are module globals and the suite shares them."""
    before = (dict(ModelHandler.customPytorchUpscaleModels), dict(ModelHandler.customNCNNUpscaleModels))
    yield
    ModelHandler._publishCustomModels(*before)


@pytest.fixture()
def page(qapp):
    """The real General page, built offscreen: its combos are the card's own widgets.

    The backend combo is filled with the token `getModels` understands (`pytorch (cuda)`): the shell normally adds the
    items at startup, and the render-options proof reads the same combo.
    """
    built = GeneralSettingsPage()
    root = built.build()
    built.backendComboBox.clear()
    built.backendComboBox.addItem(BACKEND)
    built.backendComboBox.setCurrentIndex(0)
    built._test_root = root  # keep the C++ side alive for the duration
    yield built
    root.deleteLater()


@pytest.fixture()
def glue(page):
    """The glue's model-list surface over the real page handles."""
    instance = _Glue()
    instance.page_handles = SimpleNamespace(general=page._handles)
    instance.settings = SimpleNamespace(settings={})
    instance.parent = _Parent()
    return instance


@pytest.fixture()
def models_tree(tmp_path, monkeypatch):
    """An empty custom-models tree that the glue's own refresh path reads.

    `totalModels` is module state shared by the whole suite, so a file that ran earlier can leave entries from the REAL
    models directory in it. This fixture therefore starts from a scan of ITS OWN tree and puts the previous contents back
    afterwards: without that, a snapshot taken by `populateModels` (real tree) and a refresh against the patched tree
    disagree - measured when this file ran after `test_custom_model_import_row.py`, which lost four real entries.
    """
    tree = tmp_path / "models"
    tree.mkdir()
    monkeypatch.setattr(ModelHandler, "CUSTOM_MODELS_PATH", str(tree))
    # A scan never spawns the bundled interpreter in a test: a fake `.pth` would cost a torch import per file, and the
    # measurement itself is pinned by `test_a_custom_model_scale_is_probed_once_and_cached`.
    monkeypatch.setattr(ModelHandler, "_probe_model_scale", lambda path: (0, ""))
    import os as _os

    monkeypatch.setattr(ModelHandler, "_probe_model_scales",
                        lambda paths: {_os.path.realpath(p): (0, "", "") for p in paths})
    previous = dict(ModelHandler.totalModels)
    ModelHandler.rescanCustomModels()
    try:
        yield tree
    finally:
        ModelHandler.totalModels.clear()
        ModelHandler.totalModels.update(previous)


def _import(tree: Path, name: str = IMPORTED, payload: bytes = b"not a real checkpoint") -> Path:
    path = tree / name
    path.write_bytes(payload)
    return path


def _texts(combo) -> tuple[str, ...]:
    return tuple(combo.itemText(index) for index in range(combo.count()))


def _settle_refresh(qapp, glue) -> None:
    """Wait for the background re-scan to land (its completion hops back on a zero timer)."""
    deadline = time.time() + 30
    while getattr(glue, "_models_refreshing", False) and time.time() < deadline:
        qapp.processEvents()
    qapp.processEvents()


# --- 1. one re-scan, in place ------------------------------------------------------------------------------------


def test_the_rescan_publishes_into_the_objects_every_list_already_holds(models_tree):
    """A caller that kept `getModels`' result must see the new model without asking again.

    Replacing the module globals instead of filling them would leave the window's lists on the startup snapshot -
    exactly the defect the report describes, only quieter.
    """
    live = ModelView.getModels(BACKEND)[1]
    identity = id(live)
    assert IMPORTED not in live

    _import(models_tree)
    assert ModelHandler.rescanCustomModels() is True

    assert id(ModelView.getModels(BACKEND)[1]) == identity, "the live table was replaced, not filled"
    # The scale is MEASURED, not invented: the fixture's file is not a real model, so nothing can read a factor out of
    # it and the entry claims `0` (unknown) instead of the historical 4 (see `test_a_custom_model_scale_is_measured_...`).
    assert live[IMPORTED] == (IMPORTED, IMPORTED, 0, "custom")
    assert IMPORTED in ModelHandler.totalModels


def test_no_other_module_lists_the_models_tree():
    """The reader lives in `ModelHandler`; a page that lists the tree itself would be the second implementation."""
    offenders = []
    for path in (ROOT / "src").rglob("*.py"):
        if path.name == "ModelHandler.py":
            continue
        source = path.read_text(encoding="utf-8")
        for needle in ("os.listdir(CUSTOM_MODELS_PATH", "os.scandir(CUSTOM_MODELS_PATH",
                       "listdir(CUSTOM_MODELS_PATH"):
            if needle in source:
                offenders.append(f"{path.relative_to(ROOT)}: {needle}")
    assert not offenders, "the models tree is read outside ModelHandler: " + "; ".join(offenders)


# --- 2. the import: once, selected, and read by the render -------------------------------------------------------


def test_an_imported_model_appears_once_and_keeps_the_selection(qapp, glue, page, models_tree):
    """The combo gains ONE entry, the model the user was on stays chosen, and the new one can be picked."""
    glue.populateModels(BACKEND)
    combo = page._handles.upscaleModelComboBox
    assert combo.count() > 2
    shipped = combo.itemText(1)
    combo.setCurrentIndex(1)

    _import(models_tree)
    glue.refreshModels()
    _settle_refresh(qapp, glue)

    entries = _texts(combo)
    assert entries.count(IMPORTED) == 1, f"{IMPORTED} is listed {entries.count(IMPORTED)} times"
    assert combo.currentText() == shipped, "the refresh moved the selection off a model that still exists"

    combo.setCurrentIndex(combo.findText(IMPORTED))
    assert combo.currentText() == IMPORTED


def test_the_new_model_reaches_the_options_the_render_reads(qapp, glue, page, models_tree):
    """`getCurrentRenderOptions` is the shipped method, extracted by AST and bound to a stand-in window.

    This is the end of the chain the report cares about: the selection is not merely painted - it is the name the
    render's option set resolves to a model FILE and the `custom` arch (which is also what skips the download
    path, `REAL-Video-Enhancer.py:714`).
    """
    glue.populateModels(BACKEND)
    _import(models_tree)
    glue.refreshModels()
    _settle_refresh(qapp, glue)

    combo = page._handles.upscaleModelComboBox
    combo.setCurrentIndex(combo.findText(IMPORTED))
    page.upscaleCheckBox.setChecked(True)
    window = _render_window(page)

    options = window.getCurrentRenderOptions(input_file="/videos/clip.mkv", output_path="/videos/clip_out.mkv")

    assert not isinstance(options, int), "getCurrentRenderOptions refused the configuration"
    assert options.upscaleModelFile == IMPORTED
    assert options.upscaleModelArch == "custom"


def _render_window(page) -> SimpleNamespace:
    """`getCurrentRenderOptions` bound to the page's own combos, everything else the smallest fake it reads."""
    source = (ROOT / "REAL-Video-Enhancer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    main_window = next(node for node in tree.body
                       if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    wanted = {"getCurrentRenderOptions", "getInterpolationMultiplier"}
    found = [node for node in main_window.body
             if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in found} == wanted

    from src.render.RenderQueue import RenderOptions
    from src.app import models as model_io
    # The extracted method reads the module-level HDR rule (`src.media.video_probe.hdr_mode_wanted`); the fake namespace below
    # is this test's stand-in for the module's globals, so every helper the method calls is provided here.
    from src.media.video_probe import hdr_mode_wanted

    def _refuse(_message, _parent=None, timeout=0):  # a dialog must never open in this run
        raise AssertionError("getCurrentRenderOptions tried to open a dialog")

    namespace = {
        "RenderOptions": RenderOptions,
        "getModels": ModelView.getModels,
        "model_io": model_io,
        "NotificationOverlay": _refuse,
        "DownloadModel": object,
        "hdr_mode_wanted": hdr_mode_wanted,
    }
    exec(compile(ast.Module(body=found, type_ignores=[]), "REAL-Video-Enhancer.py", "exec"), namespace)

    general = page._handles
    window = SimpleNamespace(
        page_handles=SimpleNamespace(
            general=general,
            output=SimpleNamespace(scene_change_detection_method=SimpleNamespace(currentText=lambda: "None")),
            advanced=SimpleNamespace(
                tilingCheckBox=SimpleNamespace(isChecked=lambda: False),
                tileSizeComboBox=SimpleNamespace(currentText=lambda: "512"),
                benchmarkModeCheckBox=SimpleNamespace(isChecked=lambda: False),
                dynamicScaledOpticalFlowCheckBox=SimpleNamespace(isChecked=lambda: False),
                ensembleCheckBox=SimpleNamespace(isChecked=lambda: False),
            ),
            encoder=SimpleNamespace(EncoderCommand=SimpleNamespace(text=lambda: "")),
        ),
        settings=SimpleNamespace(settings={"auto_hdr_mode": "False"}),
        isVideoLoaded=True,
        videoWidth=1440,
        videoHeight=1080,
        videoFps=24.0,
        videoFrameCount=493,
        videoHDR=False,
        videoBitDepth=8,
    )
    for name in wanted:
        setattr(window, name, types.MethodType(namespace[name], window))
    return window


# --- 3. nothing changed on disk, nothing changed on screen --------------------------------------------------------


def test_a_cancelled_import_leaves_every_list_exactly_as_it_was(qapp, glue, page, models_tree):
    """The dialog's "cancel" is the ordinary failed import: no file, so no rebuild and no repaint."""
    glue.populateModels(BACKEND)
    combos = (
        page._handles.interpolateModelComboBox,
        page._handles.upscaleModelComboBox,
        page._handles.deblurModelComboBox,
        page._handles.denoiseModelComboBox,
        page._handles.decompressModelComboBox,
    )
    before = [(combo, _texts(combo), combo.currentText()) for combo in combos]

    glue._importCustomModel("pytorch")           # the stand-in writes nothing: the user cancelled
    _settle_refresh(qapp, glue)

    assert glue.parent.imported == ["pytorch"], "the button still goes through the window's one dialog"
    for combo, texts, current in before:
        assert _texts(combo) == texts
        assert combo.currentText() == current
    assert glue.parent.details_updates == 0, "a cancelled import repainted the card for nothing"


def test_a_duplicate_import_is_listed_once_and_changes_nothing(qapp, glue, page, models_tree):
    """Importing a name the catalogue already has is a no-op: one entry, same lists, same selection."""
    glue.populateModels(BACKEND)
    _import(models_tree)
    glue.refreshModels()
    _settle_refresh(qapp, glue)
    combo = page._handles.upscaleModelComboBox
    combo.setCurrentIndex(combo.findText(IMPORTED))
    texts = _texts(combo)
    current = combo.currentText()
    details_before = glue.parent.details_updates

    _import(models_tree)                         # the same filename again, the same tree
    glue.refreshModels()
    _settle_refresh(qapp, glue)
    assert glue.parent.details_updates == details_before, "a duplicate import rebuilt the lists"
    assert _texts(combo) == texts
    assert _texts(combo).count(IMPORTED) == 1
    assert combo.currentText() == current


# --- 4. the cost of the refresh on a large tree -------------------------------------------------------------------


def test_the_refresh_is_bounded_on_a_large_models_tree(qapp, glue, page, models_tree, capsys):
    """A large tree must not block the GUI thread for a visible time.

    The tree is 400 entries (200 `.pth` files, 200 NCNN directories) - far more than any real custom-models folder.
    The scan itself (with its probes) runs on the thread pool now; what is measured here is the GUI-thread cost
    of STARTING a refresh, printed so `DONE.md` can quote it instead of this file restating a measurement.
    """
    for index in range(200):
        (models_tree / f"bulk_{index:03d}.pth").write_bytes(b"x")
        (models_tree / f"bulk_ncnn_{index:03d}").mkdir()
    glue.populateModels(BACKEND)
    glue.refreshModels()
    _settle_refresh(qapp, glue)
    details = glue.parent.details_updates

    started = time.perf_counter()
    glue.refreshModels()
    elapsed = time.perf_counter() - started
    _settle_refresh(qapp, glue)

    print(f"refresh start on a 400-entry tree: {elapsed * 1000:.1f} ms (the scan itself runs in the background)")
    assert elapsed < 0.5, f"starting the refresh blocked the GUI thread for {elapsed:.2f} s"
    assert glue.parent.details_updates == details, "the second scan of an unchanged tree must not rebuild"
    imported = _import(models_tree, name="late_import_4x.pth")
    assert imported.exists()
    started = time.perf_counter()
    glue.refreshModels()
    elapsed = time.perf_counter() - started
    _settle_refresh(qapp, glue)
    print(f"refresh start after one added model on a 400-entry tree: {elapsed * 1000:.1f} ms")
    assert elapsed < 0.5, f"starting the refresh blocked the GUI thread for {elapsed:.2f} s"
    assert "late_import_4x.pth" in _texts(page._handles.upscaleModelComboBox)


def test_a_custom_model_scale_is_probed_once_and_cached(models_tree, monkeypatch):
    """A dropped-in model's factor comes from the FILE (the loader, as chaiNNer reads it), and is cached per bytes.

    `scanCustomModels` wrote `4` for EVERY custom file, so `2x-Custom-Anime(1).pth` - a 2x model with a 2880x2160
    output - entered `RenderOptions.modelScale` as 4 and every reader believed it (measured 2026-12-10: the preview's
    full-resolution box came out 5760x4320). A name-based guess is no better.

    chaiNNer's loader IS spandrel (`get_model_info.py` answers `ModelDescriptor.scale`) and this app's backend loads
    models the same way (`upscale_model_wrapper.load_model`); spandrel needs torch, which only the app's BUNDLED
    interpreter has, so the probe is a subprocess there and its answer is cached by `(path, mtime, size)`.
    """
    import os

    from src.models import ModelHandler

    model_path = os.path.join(str(models_tree), "2x-Custom-Anime(1).pth")
    with open(model_path, "wb") as handle:
        handle.write(b"not a real model")

    probes: list = []
    monkeypatch.setattr(ModelHandler, "_probe_model_scale",
                        lambda path: (probes.append(path), (2, ""))[1])
    assert ModelHandler._custom_model_scale("2x-Custom-Anime(1).pth", model_path) == 2
    assert ModelHandler._custom_model_scale("2x-Custom-Anime(1).pth", model_path) == 2
    assert len(probes) == 1, "the cache did not answer the second scan"

    # The cache is keyed by the file's own bytes: a changed file is probed again.
    with open(model_path, "wb") as handle:
        handle.write(b"changed")
    assert ModelHandler._custom_model_scale("2x-Custom-Anime(1).pth", model_path) == 2
    assert len(probes) == 2, "a changed model was answered from a stale cache entry"


def test_a_probed_model_with_no_scale_claims_no_scale(models_tree, monkeypatch):
    """A probe that cannot name a scale leaves the entry at `0` (unknown), never at the historical 4."""
    import os

    from src.models import ModelHandler

    model_path = os.path.join(str(models_tree), "mystery.pth")
    with open(model_path, "wb") as handle:
        handle.write(b"not a model")
    monkeypatch.setattr(ModelHandler, "_probe_model_scale", lambda path: (0, "UnsupportedModelError: ?"))
    assert ModelHandler._custom_model_scale("mystery.pth", model_path) == 0
    assert ModelHandler._custom_model_scale("model.pth", None) == 0



def test_a_model_nothing_can_read_claims_no_scale():
    """An unreadable file answers `0` (unknown), never the historical 4."""
    from src.models import ModelHandler

    assert ModelHandler._custom_model_scale("model.pth", "/nowhere/model.pth") == 0


def test_one_reader_answers_what_a_model_IS(models_tree, monkeypatch):
    """`model_facts` is the ONE answer to a model's file, architecture and scale - catalogue, probe, or unknown.

    The tuple `(file, download, scale, arch)` used to be read by index in every consumer, so each one had its own idea
    of what a missing number means; the catalogue wrote `4` for every custom entry and the preview believed it enough to
    ask for a 5760x4320 picture over a 2880x2160 output (measured 2026-12-10). This pins the three sources a fact can
    have, and that an unknown name is `None` rather than a default.
    """
    import os

    from src.models import ModelHandler

    # A shipped model: the catalogue states its scale. The name comes FROM the table (the catalogue changes), and the
    # entry states a factor - that is the case the probe must never override.
    table = ModelView.getModels("pytorch (cuda)")[1]
    shipped_name = next(name for name, entry in table.items() if int(entry[2] or 0) > 0)
    shipped = ModelView.model_facts("upscale", shipped_name, "pytorch (cuda)")
    assert shipped is not None and shipped.source == "catalog" and shipped.scale > 0

    # A custom entry: the LOADER's measurement, cached per bytes.
    model_path = os.path.join(str(models_tree), "2x-Custom-Anime(1).pth")
    with open(model_path, "wb") as handle:
        handle.write(b"not a real model")
    monkeypatch.setattr(ModelHandler, "_probe_model_scale", lambda path: (2, ""))
    monkeypatch.setattr(ModelHandler, "_probe_model_scales",
                        lambda paths: {os.path.realpath(p): (2, "RealESRGAN Compact", "") for p in paths})
    ModelHandler.rescanCustomModels()
    measured = ModelView.model_facts("upscale", "2x-Custom-Anime(1).pth", "pytorch (cuda)")
    assert measured is not None and measured.source == "probe" and measured.scale == 2
    assert measured.arch == "custom", "the render path still needs the custom directory sentinel"
    assert measured.architecture == "RealESRGAN Compact"

    # Nothing could measure it: `unknown`, never the historical 4.
    unknown_path = os.path.join(str(models_tree), "mystery.pth")
    with open(unknown_path, "wb") as handle:
        handle.write(b"not a model")
    monkeypatch.setattr(ModelHandler, "_probe_model_scale", lambda path: (0, "UnsupportedModelError: ?"))
    monkeypatch.setattr(ModelHandler, "_probe_model_scales",
                        lambda paths: {os.path.realpath(p): (0, "", "UnsupportedModelError: ?") for p in paths})
    ModelHandler.rescanCustomModels()
    unknown = ModelView.model_facts("upscale", "mystery.pth", "pytorch (cuda)")
    assert unknown is not None and unknown.source == "unknown" and unknown.scale == 0
    assert unknown.architecture == ""

    # A name no catalogue holds is None, not a made-up entry.
    assert ModelView.model_facts("upscale", "nothing-like-this.pth", "pytorch (cuda)") is None


def test_no_consumer_reads_the_model_tuple_itself():
    """The catalogue's tuple has ONE reader: `model_facts`. A consumer that indexes it re-invents the meaning of 0.

    The `[2]` (scale) was read by the render's option builder and by the spin box's ceiling in
    `REAL-Video-Enhancer.py`, and each had its own fallback; the catalogue's `4` for every custom entry was never
    questioned. This is the guard: no module outside `ModelHandler` indexes a `*Models[...]` entry by position.
    """
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    patterns = ("Models", "totalModels")
    offenders: list[str] = []

    def visit(node, path: pathlib.Path) -> None:
        for child in ast.walk(node):
            if not isinstance(child, ast.Subscript):
                continue
            inner = child.value
            if not isinstance(inner, ast.Subscript):
                continue
            target = inner.value
            name = getattr(target, "id", "") or getattr(target, "attr", "")
            index = getattr(child.slice, "value", None)
            if name.endswith(patterns) and isinstance(index, int):
                offenders.append(f"{path.name}:{child.lineno}")

    for path in list((root / "src").rglob("*.py")) + [root / "REAL-Video-Enhancer.py"]:
        if path.name == "ModelHandler.py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:                     # pragma: no cover - a file this suite cannot parse is not its subject
            continue
        visit(tree, path)

    assert offenders == [], f"the model tuple is indexed outside `model_facts`: {offenders}"


# --- frozen child env on the two bundled-interpreter scale probes -----------------------------------------------------


def _install_scale_probes(monkeypatch, tmp_path):
    """Fake the portable interpreter's scale-probe subprocess; no real interpreter or model is loaded."""
    python = tmp_path / "python3"
    python.write_text("# fake portable interpreter\n", encoding="utf-8")
    import src.constants as constants

    monkeypatch.setattr(constants, "PYTHON_EXECUTABLE_PATH", str(python))
    monkeypatch.setattr(constants, "CWD", str(tmp_path))

    calls = []

    def fake_run(argv, *, capture_output, text, timeout, **kwargs):
        calls.append((argv, {"capture_output": capture_output, "text": text, "timeout": timeout, **kwargs}))
        model_paths = [arg for arg in argv[4:] if arg.endswith(".pth")]
        if argv[2] == ModelHandler._SCALE_PROBE:
            stdout = json.dumps({"scale": 2, "arch": "ESRGAN"}) + "\n"
        else:
            assert argv[2] == ModelHandler._SCALE_PROBE_BATCH
            stdout = "".join(
                json.dumps({"path": path, "scale": 4, "arch": "RealESRGAN"}) + "\n"
                for path in model_paths
            )
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


@pytest.mark.parametrize("frozen", [True, False])
@pytest.mark.parametrize("batched", [False, True])
def test_model_scale_probes_pass_sanitized_env_when_frozen_only(
    monkeypatch, tmp_path, frozen, batched
):
    if frozen:
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(sys, "_MEIPASS", "/opt/rve/_internal", raising=False)
    else:
        monkeypatch.delattr(sys, "frozen", raising=False)
        monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rve/_internal:/usr/lib")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    monkeypatch.setenv("KEEP", "yes")

    calls = _install_scale_probes(monkeypatch, tmp_path)
    model = str(tmp_path / "model.pth")
    Path(model).write_bytes(b"fake model")

    if batched:
        result = ModelHandler._probe_model_scales([model])
        assert result[os.path.realpath(model)][0] == 4
    else:
        assert ModelHandler._probe_model_scale(model) == (2, "")

    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv[0] == str(tmp_path / "python3")
    assert argv[1] == "-c"
    assert argv[3] == str(tmp_path)
    if frozen:
        env = kwargs["env"]
        assert env is not None
        assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"
        assert "LD_LIBRARY_PATH_ORIG" not in env
        assert env["KEEP"] == "yes"
    else:
        assert kwargs["env"] is None
