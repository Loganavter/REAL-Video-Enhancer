"""Foundation tests for the static RU catalogue domain modules and the scanner's merged catalogue.

Wave F creates four pure-data modules (``ru_queue``, ``ru_shell``, ``ru_downloads``, ``ru_settings``), merges their
``RU`` dicts into ``i18n.TRANSLATIONS["ru"]`` at import time and teaches ``check_rve_translations.load_catalogue`` to
merge the same four modules after the base literal. These tests pin that contract: modules stay Qt-free and
independently importable, the runtime table is the exact base+modules merge (collisions raise), and the scanner
resolves module keys, reports cross-module/base duplicates as ``duplicate-key`` findings, tolerates missing module
files for synthetic fixtures and fails closed on a malformed module literal.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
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
    "ru_queue.py",
    "ru_shell.py",
    "ru_downloads.py",
    "ru_settings.py",
)
_QT_ROOTS = frozenset({"PySide6", "PySide2", "PyQt5", "PyQt6", "sli_ui_toolkit"})

#: Base literal unique entries: 299 after the 2026-11-24 dead-key cleanup; W2 replaced the two reuse-checkbox
#: labels with "Reuse cel", "Auto (calibrate)" and the one selector tooltip (299 - 2 + 3 = 300); the 2026-12-25
#: tooltip copy replaces that one long selector tooltip with the short Frame Reuse title + three bullets (300 - 1 + 4 = 303).
BASE_RU_KEY_COUNT = 303


def _load_scanner():
    name = "rve_check_rve_translations_catalogue_modules"
    spec = importlib.util.spec_from_file_location(name, SCANNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scanner = _load_scanner()


def _ru_source(table: dict[str, str]) -> str:
    entries = "\n".join(f"        {key!r}: {value!r}," for key, value in table.items())
    return (
        "TRANSLATIONS: dict[str, dict[str, str]] = {\n"
        "    'ru': {\n"
        f"{entries}\n"
        "    },\n"
        "}\n"
    )


def _make_repo(
    tmp_path: Path,
    *,
    base: dict[str, str] | None = None,
    modules: dict[str, str] | None = None,
    fixture: str = 'widget.setText(i18n.translate("Known"))\n',
) -> Path:
    catalogue = tmp_path / "src" / "ui" / "text" / "i18n.py"
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    catalogue.write_text(_ru_source(base if base is not None else {"Known": "Известно"}), encoding="utf-8")
    for name, source in (modules or {}).items():
        (catalogue.parent / name).write_text(source, encoding="utf-8")
    target = tmp_path / "src" / "ui" / "fixture.py"
    target.write_text(fixture, encoding="utf-8")
    allow_path = tmp_path / "src" / "devtools" / "i18n_allowlist.txt"
    allow_path.parent.mkdir(parents=True, exist_ok=True)
    allow_path.write_text("[baseline]\n\n[allow]\n", encoding="utf-8")
    return tmp_path


def _base_literal_node() -> ast.Dict:
    path = ROOT / "src" / "ui" / "text" / "i18n.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "TRANSLATIONS":
            if isinstance(node.value, ast.Dict):
                for key_node, value_node in zip(node.value.keys, node.value.values):
                    if isinstance(key_node, ast.Constant) and key_node.value == "ru" and isinstance(value_node, ast.Dict):
                        return value_node
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "TRANSLATIONS" for target in node.targets
        ):
            if isinstance(node.value, ast.Dict):
                for key_node, value_node in zip(node.value.keys, node.value.values):
                    if isinstance(key_node, ast.Constant) and key_node.value == "ru" and isinstance(value_node, ast.Dict):
                        return value_node
    raise AssertionError("TRANSLATIONS['ru'] literal not found in src/ui/text/i18n.py")


# --- module files: pure data, no Qt, standalone importable ------------------------------------------------


@pytest.mark.parametrize("filename", DOMAIN_MODULES)
def test_domain_module_is_pure_data_without_qt_imports(filename):
    path = ROOT / "src" / "ui" / "text" / filename
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in _QT_ROOTS, (filename, alias.name)
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            assert root not in _QT_ROOTS, (filename, node.module)

    # Standalone file load (no package import) proves the module carries no hidden runtime dependency.
    spec = importlib.util.spec_from_file_location(f"_rve_standalone_{filename[:-3]}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert isinstance(module.RU, dict)

    # Package import path used by i18n.py exposes the same dict name.
    packaged = importlib.import_module(f"src.ui.text.{filename[:-3]}")
    assert isinstance(packaged.RU, dict)
    assert all(isinstance(key, str) and isinstance(value, str) for key, value in packaged.RU.items())


# --- runtime merge ----------------------------------------------------------------------------------------


def test_merge_ru_tables_merges_in_order_and_raises_on_duplicate():
    from src.ui.text import i18n

    base = {"Loaded {n} videos": "Загружено {n} видео"}
    domain = {"Finish": "Готово"}
    empty: dict[str, str] = {}
    merged = i18n._merge_ru_tables(base, domain, empty)
    assert merged == {"Loaded {n} videos": "Загружено {n} видео", "Finish": "Готово"}
    assert list(merged) == ["Loaded {n} videos", "Finish"]
    assert base == {"Loaded {n} videos": "Загружено {n} видео"}, "the merger must not mutate its inputs"

    with pytest.raises(ValueError, match="Reuse"):
        i18n._merge_ru_tables({"Reuse": "Переиспользование"}, {"Reuse": "Повтор"})
    with pytest.raises(ValueError, match=r"Loaded \{n\} videos"):
        i18n._merge_ru_tables(base, {"Loaded {n} videos": "Загружено {n} видео"})


def test_runtime_ru_table_is_merged_base_plus_domain_modules():
    from src.ui.text import i18n

    ru_node = _base_literal_node()
    keys = [key.value for key in ru_node.keys]
    assert len(keys) == BASE_RU_KEY_COUNT, f"base RU literal key count drifted: {len(keys)}"
    assert len(set(keys)) == len(keys), "the base RU literal contains a duplicate source key"
    base = {
        key_node.value: ast.literal_eval(value_node)
        for key_node, value_node in zip(ru_node.keys, ru_node.values)
    }
    assert len(base) == BASE_RU_KEY_COUNT

    expected: dict[str, str] = {}
    for table in [base, *(getattr(importlib.import_module(f"src.ui.text.{name[:-3]}"), "RU") for name in DOMAIN_MODULES)]:
        for key, value in table.items():
            assert key not in expected, f"duplicate RU key across base/modules: {key!r}"
            expected[key] = value
    assert i18n.TRANSLATIONS["ru"] == expected
    for key, value in base.items():
        assert i18n.translate(key, "ru") == value


# --- scanner: merged catalogue, duplicates, missing modules, malformed literals ----------------------------


def test_scanner_merges_modules_resolves_module_keys_and_reports_cross_table_duplicates(tmp_path):
    root = _make_repo(
        tmp_path,
        base={"Known": "Известно"},
        modules={
            "ru_queue.py": (
                '"""queue"""\n'
                'RU: dict[str, str] = {\n'
                '    "From queue": "Из очереди",\n'
                '    "Known": "Дубликат",\n'
                '}\n'
            ),
            "ru_shell.py": (
                '"""shell"""\n'
                'RU = {\n'
                '    "From queue": "Дубликат модуля",\n'
                '    "Shell only": "Оболочка",\n'
                '}\n'
            ),
        },
        fixture=(
            'widget.setText(i18n.translate("From queue"))\n'
            'widget.setText(i18n.translate("Shell only"))\n'
            'widget.setText(i18n.translate("Known"))\n'
        ),
    )
    catalogue = scanner.load_catalogue(root)
    assert {"Known", "From queue", "Shell only"} <= set(catalogue.keys)
    assert "From queue" in catalogue.keys and "Shell only" in catalogue.keys
    duplicate_keys = {key for key, _line, _first_line in catalogue.duplicates}
    assert duplicate_keys == {"Known", "From queue"}, catalogue.duplicates

    report = scanner.scan_repository(root, root / "src" / "devtools" / "i18n_allowlist.txt")
    duplicate_findings = [f for f in report.findings if f.rule == scanner.RULE_DUPLICATE_KEY]
    assert {f.subject for f in duplicate_findings} == {"Known", "From queue"}, duplicate_findings
    missing = [f for f in report.findings if f.rule == scanner.RULE_MISSING_KEY]
    assert not missing, f"module keys should resolve from the merged catalogue: {missing}"


def test_scanner_tolerates_missing_domain_modules(tmp_path):
    root = _make_repo(
        tmp_path,
        base={"Known": "Известно"},
        modules={},
        fixture='widget.setText(i18n.translate("Known"))\n',
    )
    catalogue = scanner.load_catalogue(root)
    assert catalogue.keys == {"Known": "Известно"}
    assert catalogue.duplicates == []
    report = scanner.scan_repository(root, root / "src" / "devtools" / "i18n_allowlist.txt")
    assert report.ok(), report.violations


@pytest.mark.parametrize(
    ("module_source", "message"),
    [
        ('RU = {"Bad": make_value()}\n', "non-literal"),
        ('RU = ["not", "a", "dict"]\n', "RU table not found"),
        ('OTHER = {"Bad": "x"}\n', "RU table not found"),
        ("RU = {\n", "cannot parse"),
        ('RU = {1: "x"}\n', "key must be a string literal"),
        ('RU = {"Bad": 1}\n', "must be a string literal"),
    ],
)
def test_scanner_fails_closed_on_malformed_domain_module(tmp_path, module_source, message):
    root = _make_repo(tmp_path, base={"Known": "Известно"}, modules={"ru_queue.py": module_source})
    with pytest.raises(scanner.ScanError, match=message):
        scanner.load_catalogue(root)


def test_real_tree_scanner_catalogue_matches_base_plus_modules_without_duplicates():
    catalogue = scanner.load_catalogue(ROOT)
    assert catalogue.duplicates == [], catalogue.duplicates
    assert catalogue.pack_findings == [], catalogue.pack_findings
    ru_node = _base_literal_node()
    base_keys = [key.value for key in ru_node.keys]
    assert len(base_keys) == BASE_RU_KEY_COUNT
    expected_legacy_keys = set(base_keys)
    for name in DOMAIN_MODULES:
        module = importlib.import_module(f"src.ui.text.{name[:-3]}")
        expected_legacy_keys |= set(module.RU)
    pack_keys, pack_findings = scanner.load_packs(ROOT)
    assert pack_findings == []
    assert "ui.rve_settings.label_language" in pack_keys
    expected_keys = expected_legacy_keys | set(pack_keys)
    assert set(catalogue.legacy_keys) == expected_legacy_keys
    assert set(catalogue.pack_keys) == set(pack_keys)
    assert set(catalogue.keys) == expected_keys
    assert len(catalogue.keys) == len(expected_keys)
    assert catalogue.path == "src/ui/text/i18n.py"
