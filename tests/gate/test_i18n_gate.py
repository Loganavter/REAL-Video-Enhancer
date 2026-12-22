"""The static i18n gate: semantic AST sink scanner, catalogue checks and baseline ratchet.

The scanner is the gate for RVE's English-source-key adapter: raw prose reaching a widget/dialog/toast/painter sink
must be either translated through a recognized seam or accepted as current debt with a reason. These tests prove the
scanner on small synthetic corpora (each false-negative class named explicitly) and then run it on the real tree,
where the checked-in baseline must hold and must not be silently empty.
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


def _ru_source(table: dict[str, str] | None = None) -> str:
    entries = "\n".join(f"        {key!r}: {value!r}," for key, value in (table or {}).items())
    return (
        "TRANSLATIONS: dict[str, dict[str, str]] = {\n"
        "    'ru': {\n"
        f"{entries}\n"
        "    },\n"
        "}\n"
    )


def _make_repo(
    tmp_path: Path,
    source: str,
    *,
    ru: dict[str, str] | None = None,
    filename: str = "src/ui/fixture.py",
    allowlist: str | None = None,
    raw_ru_source: str | None = None,
    extra_files: dict[str, str] | None = None,
) -> Path:
    catalogue = tmp_path / "src" / "ui" / "text" / "i18n.py"
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    catalogue.write_text(raw_ru_source if raw_ru_source is not None else _ru_source(ru), encoding="utf-8")
    target = tmp_path / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    for rel, text in (extra_files or {}).items():
        extra = tmp_path / rel
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text(text, encoding="utf-8")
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
        ("warn", 'warn(self, "Hello!")\n', "Hello!"),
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
    ru = {
        "Hello": "Привет",
        "Loaded {n} videos": "Загружено {n} видео",
        "Tooltip title": "Заголовок",
        "Tooltip line": "Строка",
        "Finish": "Готово",
    }
    source = (
        'from PySide6.QtCore import QCoreApplication\n'
        'from src.ui.text import i18n\n'
        'from src.ui.text.i18n import tr\n'
        'widget.setText(QCoreApplication.translate("MainWindow", "Hello", None))\n'
        'widget.setToolTip(i18n.translate("Hello"))\n'
        'widget.setText(i18n.tr("Hello"))\n'
        'NotificationOverlay(i18n.trf("Loaded {n} videos", n=n), self)\n'
        'widget.setToolTip(i18n.tooltip("Tooltip title", "Tooltip line"))\n'
        'widget.setText(tr("Hello"))\n'
        'def run(translate=None):\n'
        '    tr_cb = translate or (lambda text: text)\n'
        '    widget.setText(tr_cb("Finish"))\n'
    )
    root = _make_repo(tmp_path, source, ru=ru)
    report = _scan(root)
    assert not report.findings, report.findings
    assert report.ok(), report.violations


def test_tooltip_parts_are_checked_individually(tmp_path):
    root = _make_repo(
        tmp_path,
        'widget.setToolTip(i18n.tooltip("Known title", "Missing line"))\n',
        ru={"Known title": "Заголовок"},
    )
    report = _scan(root)
    missing = [f for f in report.findings if f.rule == scanner.RULE_MISSING_KEY]
    assert [f.subject for f in missing] == ["Missing line"], missing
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
    root = _make_repo(tmp_path, 'widget.setText(i18n.translate("Not in table"))\n', ru={})
    report = _scan(root)
    missing = [f for f in report.findings if f.rule == scanner.RULE_MISSING_KEY]
    assert [f.subject for f in missing] == ["Not in table"]
    assert not report.ok()


def test_placeholder_mismatch_empty_translation_markup_and_duplicate_keys(tmp_path):
    raw = (
        "TRANSLATIONS: dict[str, dict[str, str]] = {\n"
        "    'ru': {\n"
        "        'Hello {name}': 'Привет',\n"
        "        'Blank': '',\n"
        "        'Markup': '<b>Привет</b>',\n"
        "        'Reuse': 'Переиспользование',\n"
        "        'Reuse': 'Переиспользование',\n"
        "    },\n"
        "}\n"
    )
    root = _make_repo(
        tmp_path,
        'widget.setText(i18n.translate("Hello {name}"))\n',
        raw_ru_source=raw,
    )
    report = _scan(root)
    rules = {f.rule for f in report.findings}
    assert scanner.RULE_PLACEHOLDER_MISMATCH in rules
    assert scanner.RULE_EMPTY_TRANSLATION in rules
    assert scanner.RULE_MARKUP in rules
    assert scanner.RULE_DUPLICATE_KEY in rules
    assert not report.ok()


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
    catalogue.write_text(_ru_source({}), encoding="utf-8")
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
    report = _scan(ROOT)
    assert report.ok(), "repository i18n gate has new violations:\n" + "\n".join(report.violations)
    assert report.files_scanned > 100, "scanner did not walk the production UI tree"
    assert report.sinks_seen > 100, "scanner saw too few semantic sinks"
    counts = report.counts_by_rule()
    assert counts.get(scanner.RULE_RAW_SINK, 0) > 0
    assert counts.get(scanner.RULE_RAW_BINDING, 0) > 0
    assert counts.get(scanner.RULE_MISSING_KEY, 0) > 0
    assert counts.get(scanner.RULE_DOMAIN_KEY, 0) > 0
    by_file = report.counts_by_file()
    assert by_file.get("src/ui/dialogs/queue_properties.py", 0) > 0
    assert by_file.get("REAL-Video-Enhancer.py", 0) > 0
    # NotificationOverlay raw toast sites are part of the reported raw-sink set.
    assert any(
        f.rule == scanner.RULE_RAW_SINK and "NotificationOverlay" in f.snippet
        for f in report.findings
    ), "the scanner no longer sees raw NotificationOverlay toast sites"
    # The checked-in baseline is real (not an empty pass) and every file is within its count.
    assert report.allowlist.baseline, "the repository baseline is empty"
    assert sum(report.allowlist.baseline.values()) > 0
    for (rule, path), count in report.allowlist.baseline.items():
        assert report.baseline_counts.get((rule, path), 0) <= count, (rule, path, count)
    # The known audit misses are present in the allowlist with reasons, not silently absent.
    allowed = {(f.rule, f.path, f.subject) for f, _entry in report.allowed_findings}
    assert (scanner.RULE_MISSING_KEY, "REAL-Video-Enhancer.py",
            "No videos could be read - {count} refused: {names}") in allowed
    assert any(rule == scanner.RULE_DOMAIN_RAW for rule, _path, _subject in allowed)


def test_repository_cli_check_and_json_report():
    assert scanner.main(["--check", "--root", str(ROOT)]) == 0
    assert scanner.main(["--json", "--root", str(ROOT)]) == 0
    report = _scan(ROOT)
    payload = report.to_dict()
    assert payload["ok"] is True
    assert payload["files_scanned"] == report.files_scanned
    assert payload["counts_by_rule"]["raw-sink"] > 0
    json.dumps(payload)
