"""The static i18n gate: semantic AST sink scanner, JSON-pack catalogue checks and baseline ratchet.

The scanner is the gate for RVE's semantic dotted-key JSON packs: raw prose reaching a widget/dialog/toast/painter sink
must be either translated through a recognized seam or accepted as current debt with a reason, and every translation
call must use a dotted key present in the packs (a legacy English source-string key or ``QCoreApplication.translate``
call is a finding). These tests prove the scanner on small synthetic corpora (each false-negative class named
explicitly) and then run it on the real tree, where the checked-in baseline must hold and must not be silently empty.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCANNER_PATH = ROOT / "src" / "devtools" / "check_rve_translations.py"


def _load_scanner():
    name = "rve_check_rve_translations"
    spec = importlib.util.spec_from_file_location(name, SCANNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scanner = _load_scanner()


def _nested(flat: dict[str, str]) -> dict:
    root: dict = {}
    for dotted, value in flat.items():
        node = root
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return root


def _packs_from_flat(en: dict[str, str], ru: dict[str, str]) -> dict[str, str]:
    return {
        "en/ui/sample.json": json.dumps(_nested(en), ensure_ascii=False),
        "ru/ui/sample.json": json.dumps(_nested(ru), ensure_ascii=False),
    }


def _default_packs() -> dict[str, str]:
    return _packs_from_flat({"ui.sample.known": "Known"}, {"ui.sample.known": "Известно"})


def _write_packs(root: Path, packs: dict[str, str]) -> None:
    for rel, text in packs.items():
        pack = root / "src" / "ui" / "text" / "i18n_packs" / rel
        pack.parent.mkdir(parents=True, exist_ok=True)
        pack.write_text(text, encoding="utf-8")


def _make_repo(
    tmp_path: Path,
    source: str,
    *,
    filename: str = "src/ui/fixture.py",
    allowlist: str | None = None,
    extra_files: dict[str, str] | None = None,
    packs: dict[str, str] | None = None,
) -> Path:
    catalogue = tmp_path / "src" / "ui" / "text" / "i18n.py"
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    catalogue.write_text('"""i18n facade; JSON packs are the catalogue."""\n', encoding="utf-8")
    target = tmp_path / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    for rel, text in (extra_files or {}).items():
        extra = tmp_path / rel
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text(text, encoding="utf-8")
    _write_packs(tmp_path, _default_packs() if packs is None else packs)
    allow_path = tmp_path / "src" / "devtools" / "i18n_allowlist.txt"
    allow_path.parent.mkdir(parents=True, exist_ok=True)
    allow_path.write_text(
        allowlist if allowlist is not None else "[baseline]\n\n[allow]\n", encoding="utf-8"
    )
    return tmp_path


def _scan(root: Path):
    return scanner.scan_repository(root, root / "src" / "devtools" / "i18n_allowlist.txt")


# --- synthetic fixtures: every sink class the audit named ----------------------------------------------------


@pytest.mark.parametrize(
    ("label", "source", "expected_subject"),
    [
        ("Text constructor", 'from sli_ui_toolkit.widgets import Text\nText(text="Hello")\n', "Hello"),
        ("Text positional", 'Text("Hello")\n', "Hello"),
        ("Button text", 'Button(text="Hello")\n', "Hello"),
        ("ButtonRow text", 'ButtonRow(text="Hello")\n', "Hello"),
        ("QLabel text", 'QLabel("Hello")\n', "Hello"),
        ("setText", 'widget.setText("Hello")\n', "Hello"),
        ("setToolTip", 'widget.setToolTip("Hello")\n', "Hello"),
        ("setStatusTip", 'widget.setStatusTip("Hello")\n', "Hello"),
        ("setPlaceholderText", 'edit.setPlaceholderText("Hello")\n', "Hello"),
        ("setWindowTitle", 'dialog.setWindowTitle("Hello")\n', "Hello"),
        ("setTitle", 'dialog.setTitle("Hello")\n', "Hello"),
        ("setAccessibleDescription", 'pane.setAccessibleDescription("Hello")\n', "Hello"),
        ("setAccessibleName", 'pane.setAccessibleName("Hello")\n', "Hello"),
        ("setMarkdown", 'panel.setMarkdown("Hello")\n', "Hello"),
        ("setHtml", 'panel.setHtml("Hello")\n', "Hello"),
        ("setPlainText", 'panel.setPlainText("Hello")\n', "Hello"),
        ("combo addItem", 'combo.addItem("Hello", "value")\n', "Hello"),
        ("combo addItems", 'combo.addItems(["Hello", "World"])\n', "Hello"),
        ("combo setItemText", 'combo.setItemText(0, "Hello")\n', "Hello"),
        ("tab setTabText", 'tabs.setTabText(0, "Hello")\n', "Hello"),
        ("NotificationOverlay", 'NotificationOverlay("Hello", self, timeout=1000)\n', "Hello"),
        ("RegularQTPopup", 'RegularQTPopup("Hello")\n', "Hello"),
        ("ConfirmPopup", 'ConfirmPopup("Hello?")\n', "Hello?"),
        ("confirm", 'confirm(self, "Hello?")\n', "Hello?"),
        ("TextOutputPopup title", 'TextOutputPopup("Hello", title="Title")\n', "Title"),
        ("TextOutputPopup", 'TextOutputPopup("Hello", title="Title")\n', "Hello"),
        ("DownloadProgressPopup title", 'DownloadProgressPopup(link=u, downloadLocation=d, title="Downloading X")\n', "Downloading X"),
        ("SetupDownloadPopup title", 'SetupDownloadPopup(jobs, title="Setting up X")\n', "Setting up X"),
        ("DisplayCommandOutputPopup title", 'DisplayCommandOutputPopup(command, title="Running Command")\n', "Running Command"),
        ("QFileDialog caption", 'QFileDialog.getOpenFileName(self, caption="Choose file")\n', "Choose file"),
        ("QFileDialog filter", 'QFileDialog.getOpenFileName(self, filter="Video files (*.mp4)")\n', "Video files (*.mp4)"),
        ("drawText", 'painter.drawText(rect, flags, "Hello")\n', "Hello"),
        ("drawStaticText", 'painter.drawStaticText(point, "Hello")\n', "Hello"),
        ("ActionSpec tip", 'ActionSpec(id="x", command=c, tip="Hello")\n', "Hello"),
        ("PropertyRow label", 'PropertyRow("Hello", value)\n', "Hello"),
        ("PropertySection title", 'PropertySection("Hello", rows)\n', "Hello"),
        ("ContextMenuAction label", 'ContextMenuAction("id", "Hello")\n', "Hello"),
    ],
)
def test_raw_prose_at_semantic_sinks_is_flagged(label, source, expected_subject, tmp_path):
    root = _make_repo(tmp_path, source)
    report = _scan(root)
    hits = [f for f in report.findings if f.rule == scanner.RULE_RAW_SINK and f.subject == expected_subject]
    assert hits, f"{label}: expected raw-sink for {expected_subject!r}; findings={report.findings}"
    assert any(v.startswith("src/ui/fixture.py") or "baseline exceeded" in v for v in report.violations)


def test_raw_fstring_prose_is_flagged_and_numeric_fstrings_are_not(tmp_path):
    root = _make_repo(
        tmp_path,
        'NotificationOverlay(f"Adding videos: {n} / {total}", self)\n'
        'NotificationOverlay(f"{n}%", self)\n'
        'NotificationOverlay(f"{width} × {height}px", self)\n',
    )
    report = _scan(root)
    raw = [f for f in report.findings if f.rule == scanner.RULE_RAW_SINK]
    subjects = [f.subject for f in raw]
    assert any("Adding videos" in s for s in subjects), subjects
    assert not any(s == "{n}%" for s in subjects), "pure numeric f-string must be data"
    assert not any("px" in s and "width" in s for s in subjects), "unit-only f-string must be data"


def test_dialog_titles_and_confirmation_labels_are_all_sinks(tmp_path):
    source = (
        'RegularQTPopup("Body", title="Instance Running")\n'
        'TextOutputPopup("Text", title="FATAL ERROR")\n'
        'ConfirmPopup("Sure?", title="Confirm Title", yes_text="Yep", no_text="Nope")\n'
        'confirm(self, "Again?", title="Confirm Title 2", yes_text="Yes!", no_text="No!")\n'
        'confirm(self, "Careful", title="Warn Title")\n'
        'title = "Bound Title"\n'
        'RegularQTPopup("Bound body", title=title)\n'
    )
    root = _make_repo(tmp_path, source)
    report = _scan(root)
    raw_subjects = {f.subject for f in report.findings if f.rule == scanner.RULE_RAW_SINK}
    expected = {
        "Body", "Instance Running", "Text", "FATAL ERROR",
        "Sure?", "Confirm Title", "Yep", "Nope",
        "Again?", "Confirm Title 2", "Yes!", "No!",
        "Careful", "Warn Title", "Bound body", "Bound Title",
    }
    assert expected <= raw_subjects, expected - raw_subjects


def test_qfiledialog_positional_captions_and_filters_are_sinks(tmp_path):
    source = (
        'QFileDialog.getOpenFileName(self, "Select File", start, "Video files (*.mp4)")\n'
        'QFileDialog.getSaveFileName(self, "Save File", start, "Video (*.mp4)")\n'
        'QFileDialog.getOpenFileNames(self, "Select Files", start, "Images (*.png)")\n'
        'QFileDialog.getExistingDirectory(self, "Pick Folder", "directory data")\n'
    )
    root = _make_repo(tmp_path, source)
    report = _scan(root)
    raw = {f.subject for f in report.findings if f.rule == scanner.RULE_RAW_SINK}
    expected = {
        "Select File", "Video files (*.mp4)", "Save File", "Video (*.mp4)",
        "Select Files", "Images (*.png)", "Pick Folder",
    }
    assert expected <= raw, expected - raw
    assert "directory data" not in raw, "getExistingDirectory's directory argument is data, not a caption/filter"


def test_drawtext_overloads_select_text_not_trailing_rect_or_flags(tmp_path):
    source = (
        'text_var = "Hello 7"\n'
        'trailing = "Not Text"\n'
        'painter.drawText(point, "Hello 1")\n'
        'painter.drawText(10, 20, "Hello 2")\n'
        'painter.drawText(rect, flags, "Hello 3")\n'
        'painter.drawText(rect, flags, "Hello 4", boundingRect)\n'
        'painter.drawText(rect, "Hello 5", option)\n'
        'painter.drawStaticText(point, "Hello 6")\n'
        'painter.drawText(rect, flags, text_var, trailing)\n'
    )
    root = _make_repo(tmp_path, source)
    report = _scan(root)
    raw = {f.subject for f in report.findings if f.rule == scanner.RULE_RAW_SINK}
    assert {f"Hello {index}" for index in range(1, 8)} <= raw, raw
    assert "Not Text" not in raw, "the trailing bounding rect/flag argument was misread as text"


def test_variable_bindings_constants_tuples_and_subscripts_are_resolved(tmp_path):
    source = (
        'module_msg = "Module Hello"\n'
        'def run():\n'
        '    msg = "Hello"\n'
        '    NotificationOverlay(msg, self)\n'
        '    widget.setText(msg)\n'
        '    a, b = "First", "World"\n'
        '    widget.setToolTip(b)\n'
        '    values = ("Tuple Hello", "Tuple World")\n'
        '    NotificationOverlay(values[1], self)\n'
        '    table = {"k": "Dict Hello"}\n'
        '    widget.setPlaceholderText(table["k"])\n'
        '    widget.setText(module_msg)\n'
        '    translated = i18n.translate("ui.sample.known")\n'
        '    widget.setText(translated)\n'
    )
    root = _make_repo(tmp_path, source)
    report = _scan(root)
    raw = {f.subject for f in report.findings if f.rule == scanner.RULE_RAW_SINK}
    assert {"Hello", "World", "Tuple World", "Dict Hello", "Module Hello"} <= raw, raw
    assert "ui.sample.known" not in raw, "a variable bound to a translated call must not be flagged raw"


def test_format_and_percent_arguments_are_checked(tmp_path):
    source = (
        'NotificationOverlay("{}".format("Hello"), self)\n'
        'widget.setText("Hello {}".format(name))\n'
        'widget.setText("%s" % "World")\n'
        'widget.setText("%s %s" % ("First", "Second"))\n'
        'msg = "Bound"\n'
        'widget.setText("{}".format(msg))\n'
        'widget.setText("{}".format(i18n.translate("ui.sample.known")))\n'
    )
    root = _make_repo(tmp_path, source)
    report = _scan(root)
    raw = {f.subject for f in report.findings if f.rule == scanner.RULE_RAW_SINK}
    assert {"Hello", "Hello {}", "World", "First", "Second", "Bound"} <= raw, raw
    assert "ui.sample.known" not in raw


def test_helper_registry_scans_audit_a4_pools(tmp_path):
    root = _make_repo(
        tmp_path,
        'widget.setText(i18n.translate("ui.sample.known"))\n',
        extra_files={
            "src/render_jobs.py": (
                'def failure_reason(error):\n'
                '    return f"{error} failed; retry"\n'
                'def state_text(state):\n'
                '    return "Not yet started"\n'
                '_SIGNAL_HOVER = {"SIGTERM": "stopped from outside the app"}\n'
            ),
            "src/ui/queue/render_jobs.py": (
                'def missing_input(jobs):\n'
                '    return "a job has no input file"\n'
            ),
            "src/render/render_failure.py": (
                'def describe_exit(code):\n'
                '    return f"the backend exited with code {code}"\n'
                'def describe_failure(codes):\n'
                '    return f"{codes} render processes failed"\n'
                '_SIGNAL_WHY = {9: "the backend crashed"}\n'
            ),
            "src/ui/use_cases/startup.py": (
                'def _format_yes_no(value):\n'
                '    return "Yes" if value else "No"\n'
                'def format_system_report():\n'
                '    return ["System Information:", f"  OS: {value}"]\n'
            ),
            "src/models/ModelHandler.py": (
                'ncnnInterpolateModels = {\n'
                '    "RIFE 4.6 (Fastest Model)": ("rife",),\n'
                '    "sudo_scene_detect": ("x",),\n'
                '}\n'
            ),
            "src/ui/dialogs/queue_properties.py": (
                'def format_boolean(value):\n'
                '    return "Yes" if bool(value) else "No"\n'
                'def format_duration(seconds):\n'
                '    return f"{seconds:.2f}"\n'
            ),
        },
    )
    report = _scan(root)
    helpers = [f for f in report.findings if f.rule == scanner.RULE_RAW_HELPER]
    pairs = {(f.path, f.subject) for f in helpers}
    expected = {
        ("src/render_jobs.py", "{error} failed; retry"),
        ("src/render_jobs.py", "Not yet started"),
        ("src/render_jobs.py", "stopped from outside the app"),
        ("src/ui/queue/render_jobs.py", "a job has no input file"),
        ("src/render/render_failure.py", "the backend exited with code {code}"),
        ("src/render/render_failure.py", "{codes} render processes failed"),
        ("src/render/render_failure.py", "the backend crashed"),
        ("src/ui/use_cases/startup.py", "Yes"),
        ("src/ui/use_cases/startup.py", "No"),
        ("src/ui/use_cases/startup.py", "System Information:"),
        ("src/ui/use_cases/startup.py", "  OS: {value}"),
        ("src/models/ModelHandler.py", "RIFE 4.6 (Fastest Model)"),
        ("src/ui/dialogs/queue_properties.py", "Yes"),
        ("src/ui/dialogs/queue_properties.py", "No"),
    }
    assert expected <= pairs, expected - pairs
    assert ("src/models/ModelHandler.py", "sudo_scene_detect") not in pairs
    assert ("src/ui/dialogs/queue_properties.py", "{seconds:.2f}") not in pairs


def test_unregistered_helper_return_is_documented_boundary(tmp_path):
    root = _make_repo(
        tmp_path,
        'widget.setText(i18n.translate("ui.sample.known"))\n',
        extra_files={"src/ui/other_helper.py": 'def other():\n    return "Raw prose"\n'},
    )
    report = _scan(root)
    assert not [f for f in report.findings if f.path == "src/ui/other_helper.py"]
    assert "does NOT resolve" in (scanner.__doc__ or "")
    assert "helper/table registry" in (scanner.__doc__ or "")


def test_data_shapes_logs_and_non_text_setters_are_not_flagged(tmp_path):
    source = (
        'Text(text="")\n'
        'Text(text="5 %")\n'
        'Text(text="512")\n'
        'Text(text="yuv420p")\n'
        'Text(text="CUDA")\n'
        'Text(text=":/icons/icons/x.svg")\n'
        'Text(text="https://example.invalid/x")\n'
        'Text(text="--encoder-flag")\n'
        'Text(text="some_setting_key")\n'
        'Text(text="—")\n'
        'log("Hello world")\n'
        'print("Hello world")\n'
        'widget.setObjectName("Hello")\n'
        'widget.setStyleSheet("QLabel { color: red; }")\n'
        'widget.setProperty("hello", "world")\n'
    )
    root = _make_repo(tmp_path, source)
    report = _scan(root)
    assert not [f for f in report.findings if f.rule in (scanner.RULE_RAW_SINK, scanner.RULE_RAW_BINDING)]
    assert report.ok(), report.violations


def test_translation_wrappers_are_accepted(tmp_path):
    packs = _packs_from_flat(
        {
            "ui.sample.hello": "Hello",
            "ui.sample.loaded": "Loaded {n} videos",
            "ui.sample.tooltip_title": "Tooltip title",
            "ui.sample.tooltip_line": "Tooltip line",
            "ui.sample.finish": "Finish",
        },
        {
            "ui.sample.hello": "Привет",
            "ui.sample.loaded": "Загружено {n} видео",
            "ui.sample.tooltip_title": "Заголовок",
            "ui.sample.tooltip_line": "Строка",
            "ui.sample.finish": "Готово",
        },
    )
    source = (
        'from src.ui.text import i18n\n'
        'from src.ui.text.i18n import tr\n'
        'widget.setToolTip(i18n.translate("ui.sample.hello"))\n'
        'widget.setText(i18n.tr("ui.sample.hello"))\n'
        'NotificationOverlay(i18n.trf("ui.sample.loaded", n=n), self)\n'
        'widget.setToolTip(i18n.tooltip("ui.sample.tooltip_title", "ui.sample.tooltip_line"))\n'
        'widget.setText(tr("ui.sample.hello"))\n'
        'def run(translate=None):\n'
        '    tr_cb = translate or (lambda text: text)\n'
        '    widget.setText(tr_cb("Finish"))\n'
    )
    root = _make_repo(tmp_path, source, packs=packs)
    report = _scan(root)
    assert not report.findings, report.findings
    assert report.ok(), report.violations


def test_legacy_source_string_calls_and_qca_translate_are_rejected(tmp_path):
    packs = _packs_from_flat(
        {"ui.sample.hello": "Hello"}, {"ui.sample.hello": "Привет"}
    )
    source = (
        'from PySide6.QtCore import QCoreApplication\n'
        'from src.ui.text import i18n\n'
        'widget.setText(QCoreApplication.translate("MainWindow", "ui.sample.hello", None))\n'
        'widget.setToolTip(i18n.translate("Hello"))\n'
        'widget.setText(i18n.tr("Hello"))\n'
        'NotificationOverlay(i18n.trf("Loaded {n} videos", n=n), self)\n'
    )
    root = _make_repo(tmp_path, source, packs=packs)
    report = _scan(root)
    qca = [f for f in report.findings if f.rule == scanner.RULE_QCA_TRANSLATE]
    assert [f.subject for f in qca] == ["ui.sample.hello"], qca
    legacy = [f for f in report.findings if f.rule == scanner.RULE_LEGACY_SOURCE_KEY]
    assert {f.subject for f in legacy} == {"Hello", "Loaded {n} videos"}, legacy
    assert not report.ok()
    assert scanner.main(["--check", "--root", str(root)]) == 1


def test_tooltip_parts_are_checked_individually(tmp_path):
    packs = _packs_from_flat(
        {"ui.sample.known_title": "Known title"}, {"ui.sample.known_title": "Заголовок"}
    )
    root = _make_repo(
        tmp_path,
        'widget.setToolTip(i18n.tooltip("ui.sample.known_title", "ui.sample.missing_line"))\n',
        packs=packs,
    )
    report = _scan(root)
    missing = [f for f in report.findings if f.rule == scanner.RULE_MISSING_KEY]
    assert [f.subject for f in missing] == ["ui.sample.missing_line"], missing
    assert not report.ok(), "a missing tooltip part must fail the gate"


def test_i18n_ok_suppression_with_reason_and_ignore_next_line(tmp_path):
    source = (
        'Text(text="Hello")  # i18n-ok: fixture data, not user-facing prose\n'
        '# i18n-ignore-next-line: fixture data, not user-facing prose\n'
        'widget.setText("World")\n'
    )
    root = _make_repo(tmp_path, source)
    report = _scan(root)
    assert not report.findings, report.findings
    assert len(report.suppressed) == 2
    assert report.ok(), report.violations


def test_self_comment_without_reason_is_rejected(tmp_path):
    root = _make_repo(tmp_path, 'Text(text="Hello")  # i18n-ok:\n')
    report = _scan(root)
    assert any(f.rule == scanner.RULE_SUPPRESSION_NO_REASON for f in report.findings), report.findings
    assert not report.ok()


def test_missing_ru_key_fails(tmp_path):
    root = _make_repo(tmp_path, 'widget.setText(i18n.translate("ui.sample.absent"))\n')
    report = _scan(root)
    missing = [f for f in report.findings if f.rule == scanner.RULE_MISSING_KEY]
    assert [f.subject for f in missing] == ["ui.sample.absent"]
    assert not report.ok()


def test_placeholder_mismatch_empty_translation_markup_and_duplicate_keys(tmp_path):
    en = (
        '{"ui": {"sample": {"hello": "Hello {name}", "blank": "Blank", '
        '"markup": "Markup", "dupe": "One", "dupe": "Two"}}}'
    )
    ru = (
        '{"ui": {"sample": {"hello": "Привет", "blank": "", '
        '"markup": "<b>Привет</b>", "dupe": "Один", "dupe": "Два"}}}'
    )
    root = _make_repo(
        tmp_path,
        'widget.setText(i18n.translate("ui.sample.hello"))\n',
        packs={"en/ui/sample.json": en, "ru/ui/sample.json": ru},
    )
    report = _scan(root)
    rules = {f.rule for f in report.findings}
    assert scanner.RULE_PLACEHOLDER_MISMATCH in rules
    assert scanner.RULE_PACK_EMPTY_VALUE in rules
    assert scanner.RULE_MARKUP in rules
    assert scanner.RULE_PACK_DUPLICATE_KEY in rules
    assert not report.ok()


def test_dynamic_encoder_domains_check_speed_rungs_and_tune_labels_as_catalogue_keys(tmp_path):
    catalogue_src = (
        'class Encoder:\n'
        '    def __init__(self, *args, **kwargs):\n'
        '        pass\n'
        '_X26X_RUNGS = ("ultrafast", "p1")\n'
        'ENCODERS = {\n'
        '    "libx264": Encoder("libx264", "-preset", _X26X_RUNGS, (),\n'
        '                        tune_option="-tune", tunes=("film", "grain")),\n'
        '}\n'
    )
    source = 'widget.setText(i18n.translate("ui.sample.known"))\n'
    en_flat = {
        "ui.sample.known": "Known",
        "ui.settings.encoder.speed.ultrafast": "ultrafast",
        "ui.settings.encoder.tune.default": "default",
        "ui.settings.encoder.tune.film": "film",
        "ui.settings.encoder.tune.grain": "grain",
    }
    ru_flat = {
        "ui.sample.known": "Известно",
        "ui.settings.encoder.speed.ultrafast": "предельно быстрая",
        "ui.settings.encoder.tune.default": "по умолчанию",
        "ui.settings.encoder.tune.film": "кино",
        "ui.settings.encoder.tune.grain": "зерно",
    }

    def _repo(sub: str, omit: str | None = None) -> Path:
        en = {k: v for k, v in en_flat.items() if k != omit}
        ru = {k: v for k, v in ru_flat.items() if k != omit}
        return _make_repo(
            tmp_path / sub,
            source,
            packs=_packs_from_flat(en, ru),
            extra_files={"src/models/VideoEncoderCatalog.py": catalogue_src},
        )

    # A missing tune label is a catalogue domain-key finding, never the removed domain-raw rule.
    report = _scan(_repo("missing-tune", "ui.settings.encoder.tune.grain"))
    domain = [f for f in report.findings if f.rule == scanner.RULE_DOMAIN_KEY]
    assert [(f.subject, f.detail) for f in domain] == [
        ("ui.settings.encoder.tune.grain", "encoder-tune")
    ], domain
    assert all(f.rule != "domain-raw" for f in report.findings)
    assert not report.ok()

    # With every speed rung and tune label in the merged catalogue, the fixture is clean.
    report = _scan(_repo("present"))
    assert not [f for f in report.findings if f.rule == scanner.RULE_DOMAIN_KEY], report.findings
    assert not [f for f in report.findings if f.rule == "domain-raw"], report.findings
    assert report.ok(), report.violations

    # Speed rungs keep their unchanged domain-key behaviour.
    report = _scan(_repo("missing-speed", "ui.settings.encoder.speed.ultrafast"))
    speed = [f for f in report.findings if f.rule == scanner.RULE_DOMAIN_KEY]
    assert [(f.subject, f.detail) for f in speed] == [
        ("ui.settings.encoder.speed.ultrafast", "_X26X_RUNGS")
    ], speed
    assert all(f.rule != "domain-raw" for f in report.findings)
    assert not report.ok()


def test_domain_raw_rule_is_retired_not_left_as_dead_allowlist_state(tmp_path):
    assert not hasattr(scanner, "RULE_DOMAIN_RAW")
    assert "domain-raw" not in scanner.ALL_RULES
    allow_path = tmp_path / "allow.txt"
    allow_path.write_text(
        "[baseline]\n\n[allow]\ndomain-raw\tsrc/models/VideoEncoderCatalog.py\t\"film\"\tretired rule\n",
        encoding="utf-8",
    )
    with pytest.raises(scanner.AllowlistError):
        scanner.load_allowlist(allow_path)


def test_encoder_tune_labels_flow_through_the_translation_seam():
    """Wave I5 translates tune labels through the i18n facade and `ui.settings.encoder.tune.*` pack keys."""
    import ast

    tree = ast.parse((ROOT / "src" / "ui" / "pages" / "encoder_options.py").read_text(encoding="utf-8"))
    func = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "populate_video_tune"
    )
    tune_label_calls = [
        node for node in ast.walk(func)
        if isinstance(node, ast.Call) and scanner._attr_chain(node.func)[-1:] == ["_tune_label"]
    ]
    assert tune_label_calls, "populate_video_tune must translate each tune label via _tune_label"
    assert any(
        isinstance(node, ast.Call) and scanner._attr_chain(node.func)[-1:] == ["tune_options"]
        for node in ast.walk(func)
    ), "populate_video_tune must source its labels from catalog.tune_options(codec)"

    from src.models import VideoEncoderCatalog as catalog
    from src.ui.pages.encoder_options import _tune_label
    from src.ui.text import i18n

    before = i18n.current_language()
    try:
        i18n.configure_i18n("en")
        assert _tune_label("film") == "film"
        i18n.emit_language_changed("ru")
        assert _tune_label("film") == "кино"
        assert _tune_label("default") == "по умолчанию"
        i18n.emit_language_changed("en")
        assert _tune_label("film") == "film"
    finally:
        i18n.emit_language_changed(before)
        i18n.configure_i18n(before)


def test_new_raw_violation_beyond_baseline_fails_and_write_baseline_records_reason(tmp_path, capsys):
    root = _make_repo(tmp_path, 'Text(text="Hello")\n')
    assert _scan(root).violations, "an empty baseline must reject the first raw site"
    # Intentional baseline write with a documented reason; the gate then passes.
    assert scanner.main([
        "--write-baseline", "--reason", "synthetic one-site baseline", "--root", str(root),
    ]) == 0
    allow_text = (root / "src" / "devtools" / "i18n_allowlist.txt").read_text(encoding="utf-8")
    assert "synthetic one-site baseline" in allow_text
    assert _scan(root).ok()
    assert scanner.main(["--check", "--root", str(root)]) == 0
    # A second raw site in the same file exceeds the baseline count.
    (root / "src" / "ui" / "fixture.py").write_text('Text(text="Hello")\nText(text="World")\n', encoding="utf-8")
    report = _scan(root)
    assert any("baseline exceeded" in v for v in report.violations), report.violations
    assert scanner.main(["--check", "--root", str(root)]) == 1


def test_allowlist_rejects_blanket_entries_and_empty_reasons(tmp_path):
    allow_path = tmp_path / "allow.txt"
    allow_path.write_text(
        "[baseline]\n\n[allow]\nraw-sink\t*\t\"Hello\"\tblanket\n", encoding="utf-8"
    )
    with pytest.raises(scanner.AllowlistError):
        scanner.load_allowlist(allow_path)
    allow_path.write_text(
        "[baseline]\n\n[allow]\nraw-sink\tsrc/ui/x.py\t\"Hello\"\t\n", encoding="utf-8"
    )
    with pytest.raises(scanner.AllowlistError):
        scanner.load_allowlist(allow_path)


def test_zero_files_or_zero_sinks_is_an_error_not_a_pass(tmp_path):
    # Catalogue only, no scan file.
    catalogue = tmp_path / "src" / "ui" / "text" / "i18n.py"
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    catalogue.write_text('"""i18n facade; JSON packs are the catalogue."""\n', encoding="utf-8")
    _write_packs(tmp_path, _default_packs())
    allow_path = tmp_path / "src" / "devtools" / "i18n_allowlist.txt"
    allow_path.parent.mkdir(parents=True, exist_ok=True)
    allow_path.write_text("[baseline]\n\n[allow]\n", encoding="utf-8")
    with pytest.raises(scanner.ScanError):
        _scan(tmp_path)
    assert scanner.main(["--check", "--root", str(tmp_path)]) == 3
    # A file with no semantic sink is also an error.
    fixture = tmp_path / "src" / "ui" / "fixture.py"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(scanner.ScanError):
        _scan(tmp_path)
    assert scanner.main(["--check", "--root", str(tmp_path)]) == 3


# --- the real repository ------------------------------------------------------------------------------------


def test_repository_baseline_holds_and_reports_meaningful_counts():
    """Strict real-tree gate: exact baseline, zero findings/allowlist debt and only documented suppressions.

    Plan-rve-i18n-audit-remediation-2026-12-23 wave G closed the temporary slice-friendly interval from wave F:
    after waves Q/S/D/O merged, the baseline is exact (empty because raw debt is 0), stale allow entries are a
    failure and any new raw site or missing dynamic key fails through the baseline/allowlist checks.
    """
    report = _scan(ROOT)
    assert report.ok(), "repository i18n gate has new violations:\n" + "\n".join(report.violations)
    assert report.files_scanned > 100, "scanner did not walk the production UI tree"
    assert report.sinks_seen > 100, "scanner saw too few semantic sinks"
    assert report.violations == []
    assert report.findings == []
    assert report.counts_by_rule() == {}
    assert report.counts_by_file() == {}
    assert report.baseline_counts == {}
    baseline = report.allowlist.baseline
    assert baseline == {}, "the closed debt state has an empty baseline"
    for (rule, path), allowed in baseline.items():
        actual = report.baseline_counts.get((rule, path), 0)
        assert actual == allowed, f"baseline mismatch for {rule} in {path}: {actual} != {allowed}"
    for (rule, path), actual in report.baseline_counts.items():
        allowed = baseline.get((rule, path), 0)
        assert actual == allowed, f"baseline mismatch for {rule} in {path}: {actual} != {allowed}"
    assert sum(report.baseline_counts.values()) == sum(baseline.values())
    assert report.stale_allow == []
    assert report.allowed_findings == []
    assert report.allowlist.allows == []
    payload = report.to_dict()
    assert payload["baseline_mismatch"] == []
    assert payload["stale_allow"] == []
    assert payload["allowed"] == []
    assert payload["findings"] == []
    # Closed state: no findings or allowlist exemptions; only documented inline suppressions remain.
    assert payload["suppressed_count"] == len(report.suppressed) == 2
    assert {row["subject"] for row in payload["suppressed"]} == {"RVE", "Downloading Python"}
    assert all(row["rule"] and row["path"] for row in payload["suppressed"])


def test_repository_cli_check_and_json_report():
    assert scanner.main(["--check", "--root", str(ROOT)]) == 0
    assert scanner.main(["--json", "--root", str(ROOT)]) == 0
    report = _scan(ROOT)
    payload = report.to_dict()
    assert payload["ok"] is True
    assert payload["violations"] == []
    assert payload["baseline_mismatch"] == []
    assert payload["stale_allow"] == []
    assert payload["allowed"] == []
    assert payload["findings"] == []
    assert payload["files_scanned"] == report.files_scanned
    assert payload["suppressed_count"] == 2
    json.dumps(payload)


# --- nested toolkit JSON packs: parity, duplicates, emptiness, malformed JSON and dotted keys ----------------


def test_pack_validator_reports_missing_extra_and_empty_keys(tmp_path):
    en = json.dumps(
        {"ui": {"sample": {"shared": "Shared", "only_en": "Only English", "empty": "Filled"}}},
        ensure_ascii=False,
    )
    ru = json.dumps(
        {"ui": {"sample": {"shared": "Общее", "only_ru": "Только русский", "empty": ""}}},
        ensure_ascii=False,
    )
    root = _make_repo(
        tmp_path,
        'widget.setText(i18n.tr("ui.sample.shared"))\n',
        packs={"en/ui/sample.json": en, "ru/ui/sample.json": ru},
    )
    report = _scan(root)
    by_rule = {f.rule: f for f in report.findings}
    assert set(by_rule) == {
        scanner.RULE_PACK_MISSING_KEY,
        scanner.RULE_PACK_EXTRA_KEY,
        scanner.RULE_PACK_EMPTY_VALUE,
    }, report.findings
    assert by_rule[scanner.RULE_PACK_MISSING_KEY].subject == "ui.sample.only_en"
    assert by_rule[scanner.RULE_PACK_EXTRA_KEY].subject == "ui.sample.only_ru"
    assert by_rule[scanner.RULE_PACK_EMPTY_VALUE].subject == "ui.sample.empty"
    assert not report.ok()
    assert scanner.main(["--check", "--root", str(root)]) == 1


def test_pack_validator_reports_duplicate_keys_within_and_across_files(tmp_path):
    en_one = json.dumps({"ui": {"sample": {"same": "Same", "ok": "Okay"}}})
    en_two = json.dumps({"ui": {"sample": {"same": "Other"}}})
    ru_one = json.dumps({"ui": {"sample": {"same": "Один", "ok": "Ок"}}}, ensure_ascii=False)
    ru_two = json.dumps({"ui": {"sample": {"same": "Два"}}}, ensure_ascii=False)
    raw_duplicate = '{"ui": {"sample": {"clash": "a", "clash": "b"}}}'
    root = _make_repo(
        tmp_path,
        'widget.setText(i18n.tr("ui.sample.ok"))\n',
        packs={
            "en/ui/one.json": en_one,
            "en/ui/two.json": en_two,
            "ru/ui/one.json": ru_one,
            "ru/ui/two.json": ru_two,
            "en/ui/raw.json": raw_duplicate,
            "ru/ui/raw.json": '{"ui": {"sample": {"clash": "x"}}}',
        },
    )
    report = _scan(root)
    duplicates = [f for f in report.findings if f.rule == scanner.RULE_PACK_DUPLICATE_KEY]
    assert duplicates, report.findings
    subjects = {f.subject for f in duplicates}
    assert "ui.sample.same" in subjects, duplicates
    assert "ui.sample.clash" in subjects, duplicates
    paths = {f.path for f in duplicates if f.subject == "ui.sample.same"}
    assert "src/ui/text/i18n_packs/en/ui/two.json" in paths
    assert "src/ui/text/i18n_packs/ru/ui/two.json" in paths
    assert not report.ok()


def test_pack_validator_fails_closed_on_malformed_json(tmp_path):
    root = _make_repo(
        tmp_path,
        'widget.setText(i18n.tr("ui.sample.ok"))\n',
        packs={"en/ui/broken.json": "{not json", "ru/ui/broken.json": "{}"},
    )
    with pytest.raises(scanner.ScanError, match="malformed JSON pack"):
        scanner.load_catalogue(root)
    assert scanner.main(["--check", "--root", str(root)]) == 3


def test_dotted_pack_keys_resolve_and_missing_dotted_keys_fail(tmp_path):
    en = json.dumps(
        {"ui": {"sample": {"known": "Known label", "title": "Title", "line": "Line"}}},
        ensure_ascii=False,
    )
    ru = json.dumps(
        {"ui": {"sample": {"known": "Известная метка", "title": "Заголовок", "line": "Строка"}}},
        ensure_ascii=False,
    )
    good = _make_repo(
        tmp_path / "good",
        'from sli_ui_toolkit.i18n import tr\n'
        'widget.setText(i18n.tr("ui.sample.known"))\n'
        'widget.setText(tr("ui.sample.known"))\n'
        'widget.setText(sli_ui_toolkit.i18n.tr("ui.sample.known"))\n'
        'widget.setToolTip(i18n.tooltip("ui.sample.title", "ui.sample.line"))\n',
        packs={"en/ui/sample.json": en, "ru/ui/sample.json": ru},
    )
    report = _scan(good)
    assert not report.findings, report.findings
    assert report.ok(), report.violations
    catalogue = scanner.load_catalogue(good)
    assert "ui.sample.known" in catalogue.pack_keys
    assert "ui.sample.known" in catalogue.keys

    bad = _make_repo(
        tmp_path / "bad",
        'widget.setText(i18n.tr("ui.sample.absent"))\n'
        'widget.setText(i18n.tooltip("ui.sample.known"))\n',
        packs={"en/ui/sample.json": en, "ru/ui/sample.json": ru},
    )
    report = _scan(bad)
    missing = [f for f in report.findings if f.rule == scanner.RULE_MISSING_KEY]
    assert [f.subject for f in missing] == ["ui.sample.absent"], report.findings
    assert not report.ok()


def test_real_tree_packs_are_clean_and_pilot_keys_are_in_catalogue():
    catalogue = scanner.load_catalogue(ROOT)
    assert catalogue.pack_findings == []
    assert "ui.rve_settings.label_language" in catalogue.pack_keys
    assert "ui.rve_settings.label_language" in catalogue.keys
    assert scanner.main(["--check", "--root", str(ROOT)]) == 0
