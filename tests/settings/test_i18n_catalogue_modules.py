"""Retirement tests for the I6 legacy-catalogue cleanup and the pack-only scanner catalogue.

The transitional substrate - four pure-data ``ru_*`` modules merged into ``i18n.TRANSLATIONS["ru"]`` and the
scanner's AST merge of those modules - is gone. The JSON packs under ``src/ui/text/i18n_packs/{en,ru}/**.json`` are
the single catalogue: these tests pin the removed symbols/modules, the preserved public facade API, and the scanner's
pack-only catalogue + strict dotted-key/missing-key behaviour on a synthetic repository and the real tree.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCANNER_PATH = ROOT / "src" / "devtools" / "check_rve_translations.py"

DOMAIN_MODULES = (
    "ru_queue",
    "ru_shell",
    "ru_downloads",
    "ru_settings",
)
LEGACY_SYMBOLS = (
    "TRANSLATIONS",
    "_merge_ru_tables",
    "_SourceTranslator",
    "_qt_translator",
)
PUBLIC_API = (
    "configure_i18n",
    "ensure_configured",
    "configure_from_settings",
    "language_name",
    "current_language",
    "translate",
    "tr",
    "trf",
    "tooltip",
    "translator",
    "bind_page",
    "install",
    "emit_language_changed",
    "LANGUAGES",
    "LANGUAGE_NAMES",
    "DEFAULT_LANGUAGE",
    "PACK_ROOT",
    "is_configured",
    "_rich",
)


def _load_scanner():
    name = "rve_check_rve_translations_catalogue_modules"
    spec = importlib.util.spec_from_file_location(name, SCANNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scanner = _load_scanner()


def _pack_text(flat: dict[str, str]) -> str:
    root: dict = {}
    for dotted, value in flat.items():
        node = root
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return json.dumps(root, ensure_ascii=False)


def _make_repo(tmp_path: Path, *, fixture: str = 'widget.setText(i18n.translate("ui.sample.known"))\n') -> Path:
    catalogue = tmp_path / "src" / "ui" / "text" / "i18n.py"
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    catalogue.write_text('"""i18n facade; JSON packs are the catalogue."""\n', encoding="utf-8")
    packs = {
        "en/ui/sample.json": _pack_text({"ui.sample.known": "Known"}),
        "ru/ui/sample.json": _pack_text({"ui.sample.known": "Известно"}),
    }
    for rel, text in packs.items():
        pack = tmp_path / "src" / "ui" / "text" / "i18n_packs" / rel
        pack.parent.mkdir(parents=True, exist_ok=True)
        pack.write_text(text, encoding="utf-8")
    target = tmp_path / "src" / "ui" / "fixture.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(fixture, encoding="utf-8")
    allow_path = tmp_path / "src" / "devtools" / "i18n_allowlist.txt"
    allow_path.parent.mkdir(parents=True, exist_ok=True)
    allow_path.write_text("[baseline]\n\n[allow]\n", encoding="utf-8")
    return tmp_path


# --- legacy modules, imports and bridge are gone ---------------------------------------------------------


@pytest.mark.parametrize("module_name", DOMAIN_MODULES)
def test_legacy_domain_module_file_and_import_are_gone(module_name):
    path = ROOT / "src" / "ui" / "text" / f"{module_name}.py"
    assert not path.exists(), f"legacy catalogue module survived: {path}"
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"src.ui.text.{module_name}")


def test_i18n_module_has_no_legacy_catalogue_or_qt_translator_bridge():
    from src.ui.text import i18n

    for symbol in LEGACY_SYMBOLS:
        assert not hasattr(i18n, symbol), f"legacy symbol survived in i18n: {symbol}"
    source = (ROOT / "src" / "ui" / "text" / "i18n.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="src/ui/text/i18n.py")
    identifiers = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    identifiers |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for symbol in LEGACY_SYMBOLS:
        assert symbol not in identifiers, f"legacy identifier still referenced: {symbol}"
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module is not None
            assert not node.module.split(".")[-1].startswith("ru_")
            assert node.module != "PySide6.QtCore" or all(
                alias.name not in {"QTranslator", "QCoreApplication"} for alias in node.names
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"src.ui.text.ru_queue", "src.ui.text.ru_shell",
                                          "src.ui.text.ru_downloads", "src.ui.text.ru_settings"}


def test_public_i18n_facade_names_are_preserved():
    from src.ui.text import i18n

    missing = [name for name in PUBLIC_API if not hasattr(i18n, name)]
    assert not missing, f"public i18n API name(s) removed: {missing}"


# --- scanner catalogue is JSON packs only ----------------------------------------------------------------


def test_scanner_pack_only_catalogue_resolves_dotted_and_rejects_missing_and_legacy_source_keys(tmp_path):
    root = _make_repo(
        tmp_path,
        fixture=(
            'widget.setText(i18n.translate("ui.sample.known"))\n'
            'widget.setText(i18n.translate("ui.sample.absent"))\n'
            'widget.setToolTip(i18n.tr("Known"))\n'
        ),
    )
    catalogue = scanner.load_catalogue(root)
    assert set(catalogue.keys) == {"ui.sample.known"}
    assert set(catalogue.pack_keys) == {"ui.sample.known"}
    assert catalogue.pack_findings == []
    assert not hasattr(catalogue, "legacy_keys")

    report = scanner.scan_repository(root, root / "src" / "devtools" / "i18n_allowlist.txt")
    missing = [f for f in report.findings if f.rule == scanner.RULE_MISSING_KEY]
    assert [f.subject for f in missing] == ["ui.sample.absent"], report.findings
    legacy = [f for f in report.findings if f.rule == scanner.RULE_LEGACY_SOURCE_KEY]
    assert [f.subject for f in legacy] == ["Known"], report.findings
    assert not report.ok()


def test_scanner_fails_closed_when_pack_tree_is_missing_without_legacy_fallback(tmp_path):
    catalogue = tmp_path / "src" / "ui" / "text" / "i18n.py"
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    catalogue.write_text('"""i18n facade; no legacy table."""\n', encoding="utf-8")
    with pytest.raises(scanner.ScanError, match="translation pack root not found"):
        scanner.load_catalogue(tmp_path)


def test_real_tree_scanner_catalogue_is_pack_only_and_clean():
    catalogue = scanner.load_catalogue(ROOT)
    pack_keys, pack_findings = scanner.load_packs(ROOT)
    assert pack_findings == [], pack_findings
    assert catalogue.pack_findings == []
    assert set(catalogue.keys) == set(catalogue.pack_keys) == set(pack_keys)
    assert catalogue.path == "src/ui/text/i18n.py"
    assert "ui.rve_settings.label_language" in catalogue.keys
    assert all(scanner._looks_like_pack_key(key) for key in catalogue.keys)
    assert scanner.main(["--check", "--root", str(ROOT)]) == 0
