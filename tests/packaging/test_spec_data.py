from __future__ import annotations

from pathlib import Path

import pytest

import spec_data

REPO_ROOT = Path(__file__).resolve().parents[2]


def _names_by_dest(entries):
    grouped = {}
    for source, dest in entries:
        grouped.setdefault(dest, set()).add(Path(source).name)
    return grouped


def test_app_data_collects_every_required_root():
    entries = spec_data.collect_app_data(REPO_ROOT)
    grouped = _names_by_dest(entries)

    # Shaders: every .qsb on disk lands under its package path.
    qsb_files = sorted((REPO_ROOT / "src/preview/widgets/shaders").glob("*.qsb"))
    assert qsb_files
    shader_names = {path.name for path in qsb_files}
    assert shader_names <= grouped["src/preview/widgets/shaders"]
    for source, dest in entries:
        if dest == "src/preview/widgets/shaders":
            assert source.endswith(".qsb")

    # Fonts: Fira Mono Medium only, with README/OFL, path preserved.
    font_names = grouped["src/ui/text/fonts"]
    assert "FiraMono-Medium.ttf" in font_names
    assert "README.md" in font_names
    assert [name for name in font_names if name.lower().endswith((".ttf", ".otf"))] == [
        "FiraMono-Medium.ttf"
    ]

    # Tile preview loops.
    tile_names = grouped["src/resources/tiles"]
    assert "interp.webp" in tile_names
    assert "upscale.webp" in tile_names
    for source, dest in entries:
        if dest == "src/resources/tiles":
            assert source.endswith(".webp")

    # i18n packs keep their language/domain subdirectories and every shipped JSON is collected.
    pack_root = REPO_ROOT / "src/ui/text/i18n_packs"
    pack_files = sorted(pack_root.rglob("*.json"))
    assert pack_files, "no JSON translation packs discovered"
    assert not list(pack_root.glob("*/pack.json")), "obsolete empty pack.json placeholders must stay removed"
    pair_set = {(source, dest) for source, dest in entries}
    for pack in pack_files:
        dest = pack.parent.relative_to(REPO_ROOT).as_posix()
        assert (str(pack), dest) in pair_set, f"translation pack not collected: {pack}"
    assert "src/ui/text/i18n_packs/en/ui/rve_settings.json" in {
        (Path(dest) / Path(source).name).as_posix() for source, dest in entries
    }
    assert "src/ui/text/i18n_packs/ru/ui/rve_settings.json" in {
        (Path(dest) / Path(source).name).as_posix() for source, dest in entries
    }

    # Theme data sits next to its loader so Path(__file__).with_name("themes.json") resolves frozen.
    assert "themes.json" in grouped["src/ui/theme"]

    # Root files resolved by HomeTab / licensing.
    assert "CHANGELOG.md" in grouped["."]
    assert "LICENSE" in grouped["."]
    assert "qt.conf" in grouped["."]
    assert "logo-v2.ico" in grouped["icons"]


def test_required_app_data_categories():
    groups = spec_data.required_app_data(REPO_ROOT)
    for category in ("shaders", "fonts", "tiles", "i18n_packs", "themes", "changelog", "license"):
        assert category in groups
        assert groups[category], f"{category} has no discovered source files"
    assert "src/ui/text/fonts/FiraMono-Medium.ttf" in groups["fonts"]
    expected_packs = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "src/ui/text/i18n_packs").rglob("*.json")
    }
    assert set(groups["i18n_packs"]) == expected_packs
    assert "src/ui/text/i18n_packs/en/ui/rve_settings.json" in groups["i18n_packs"]
    assert "src/ui/text/i18n_packs/ru/ui/rve_settings.json" in groups["i18n_packs"]
    assert not any(path.endswith("/pack.json") for path in groups["i18n_packs"])
    assert groups["themes"] == ("src/ui/theme/themes.json",)
    assert groups["changelog"] == ("CHANGELOG.md",)
    assert groups["license"] == ("LICENSE",)
    assert all(path.endswith(".qsb") for path in groups["shaders"])


def test_collect_tree_filters_and_preserves_structure(scratch):
    root = scratch()
    (root / "nested").mkdir(parents=True)
    (root / "a.qsb").write_bytes(b"a")
    (root / "ignore.txt").write_text("x", encoding="utf-8")
    (root / "nested" / "b.qsb").write_bytes(b"b")

    collected = spec_data.collect_tree(root, "shaders", include_suffixes={".QSB"})
    pairs = {(Path(source).name, dest) for source, dest in collected}
    assert pairs == {
        ("a.qsb", "shaders"),
        ("b.qsb", "shaders/nested"),
    }


def test_collect_toolkit_data_from_synthetic_install(scratch):
    toolkit_root = scratch() / "site"
    icons = toolkit_root / "sli_ui_toolkit" / "resources" / "assets" / "icons"
    shaders = (
        toolkit_root
        / "sli_ui_toolkit"
        / "ui"
        / "widgets"
        / "composite"
        / "gpu_fill"
        / "shaders"
    )
    (icons / "dark").mkdir(parents=True)
    shaders.mkdir(parents=True)
    (icons / "home.svg").write_text("<svg/>", encoding="utf-8")
    (icons / "dark" / "copy.svg").write_text("<svg/>", encoding="utf-8")
    (icons / "notes.txt").write_text("not data", encoding="utf-8")
    (shaders / "fill.vert.qsb").write_bytes(b"shader")
    (shaders / "source.frag").write_text("not qsb", encoding="utf-8")

    vendor = toolkit_root / "sli_ui_toolkit" / "_vendor" / "markdown_it"
    vendor.mkdir(parents=True)
    (vendor / "__init__.py").write_text("class MarkdownIt:\n    pass\n", encoding="utf-8")
    (vendor / "__pycache__").mkdir()
    (vendor / "__pycache__" / "stale.pyc").write_bytes(b"junk")

    entries = spec_data.collect_toolkit_data(toolkit_root)
    pairs = {(Path(source).name, dest) for source, dest in entries}
    assert pairs == {
        ("home.svg", "sli_ui_toolkit/resources/assets/icons"),
        ("copy.svg", "sli_ui_toolkit/resources/assets/icons/dark"),
        ("fill.vert.qsb", "sli_ui_toolkit/ui/widgets/composite/gpu_fill/shaders"),
        ("__init__.py", "sli_ui_toolkit/_vendor/markdown_it"),
    }

    required = spec_data.required_toolkit_data(toolkit_root)
    assert set(required["toolkit_icons"]) == {
        "sli_ui_toolkit/resources/assets/icons/home.svg",
        "sli_ui_toolkit/resources/assets/icons/dark/copy.svg",
    }
    assert required["toolkit_shaders"] == (
        "sli_ui_toolkit/ui/widgets/composite/gpu_fill/shaders/fill.vert.qsb",
    )


def test_collect_toolkit_data_missing_package_is_empty(scratch):
    assert spec_data.collect_toolkit_data(scratch()) == []
    required = spec_data.required_toolkit_data(scratch())
    assert required == {"toolkit_icons": (), "toolkit_shaders": ()}


def test_discover_project_submodules_covers_dynamic_packages():
    modules = set(spec_data.discover_project_submodules(REPO_ROOT))
    assert "src.devtools" in modules
    assert "src.ui.tabs.HomeTab" in modules
    assert "src.ui.pages.home_page" in modules
    assert "src.ui.theme.toolkit_boot" in modules
    assert "src.ui.text.i18n" in modules
    assert all(module == "src" or module.startswith("src.") for module in modules)


def test_spec_is_valid_python_and_wires_required_collection():
    spec_path = REPO_ROOT / "build" / "rve.spec"
    text = spec_path.read_text(encoding="utf-8")
    compile(text, str(spec_path), "exec")
    assert "REAL-Video-Enhancer.py" in text
    assert "collect_app_data" in text
    assert "collect_toolkit_data" in text
    assert "collect_pyside6_data" in text
    assert "collect_pyside6_binaries" in text
    assert 'collect_submodules("sli_ui_toolkit")' in text
    assert "discover_project_submodules" in text
    assert "BUILD_CONSOLE" in text
    assert "console=BUILD_CONSOLE" in text
    assert "logo-v2.ico" in text
    assert "pathex=[str(REPO_ROOT)" in text
    assert "runtime_hooks=" in text


def _runtime_relative_files(repo_root):
    repo = Path(repo_root)
    manifest = repo / "runtime" / "manifest.json"
    locks = sorted((repo / "runtime" / "locks").rglob("*"))
    expected = {"runtime/manifest.json"}
    expected.update(
        path.relative_to(repo).as_posix() for path in locks if path.is_file()
    )
    assert manifest.is_file()
    return expected


def test_collect_runtime_data_includes_manifest_and_every_lock():
    entries = spec_data.collect_runtime_data(REPO_ROOT)
    pairs = {(source, dest) for source, dest in entries}
    expected = _runtime_relative_files(REPO_ROOT)
    collected_relative = {
        (Path(dest) / Path(source).name).as_posix()
        for source, dest in entries
    }
    assert collected_relative == expected

    manifest_entry = (str(REPO_ROOT / "runtime" / "manifest.json"), "runtime")
    assert manifest_entry in pairs

    lock_files = sorted(
        path for path in (REPO_ROOT / "runtime" / "locks").rglob("*") if path.is_file()
    )
    assert len(lock_files) >= 4
    for lock in lock_files:
        relative = lock.relative_to(REPO_ROOT).as_posix()
        dest = "runtime/locks/" + lock.relative_to(REPO_ROOT / "runtime" / "locks").parent.as_posix()
        assert (str(lock), dest) in pairs, relative
        # Destination + filename equals the repo-relative runtime path (bundle _MEIPASS layout).
        assert (Path(dest) / lock.name).as_posix() == relative


def test_collect_app_data_includes_runtime_tree_under_runtime_paths():
    entries = spec_data.collect_app_data(REPO_ROOT)
    runtime_entries = {
        (Path(dest) / Path(source).name).as_posix()
        for source, dest in entries
        if (Path(dest) / Path(source).name).as_posix().startswith("runtime/")
    }
    assert runtime_entries == _runtime_relative_files(REPO_ROOT)


def test_required_app_data_lists_runtime_manifest_and_locks():
    groups = spec_data.required_app_data(REPO_ROOT)
    assert "runtime" in groups
    assert set(groups["runtime"]) == _runtime_relative_files(REPO_ROOT)
    assert "runtime/manifest.json" in groups["runtime"]
    lock_paths = [path for path in groups["runtime"] if path.startswith("runtime/locks/")]
    assert len(lock_paths) >= 4


def test_frozen_meipass_runtime_layout_resolves_manifest_and_locks(scratch, monkeypatch):
    import shutil
    import sys

    import importlib.util

    meipass = scratch() / "_MEIPASS"
    for source, dest in spec_data.collect_runtime_data(REPO_ROOT):
        target_dir = meipass / dest
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_dir / Path(source).name)

    path = REPO_ROOT / "src" / "runtime" / "manifest.py"
    spec = importlib.util.spec_from_file_location("rve_spec_data_manifest_test", path)
    manifest_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = manifest_module
    try:
        spec.loader.exec_module(manifest_module)
    finally:
        sys.modules.pop(spec.name, None)

    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)
    assert manifest_module.resolve_manifest_path() == str(meipass / "runtime" / "manifest.json")

    manifest = manifest_module.load_manifest()
    assert manifest_module.manifest_digest(manifest)
    lock_relatives = set()
    for entry in (*manifest.channels, *manifest.stacks):
        lock_relatives.update(entry.locks.values())
    assert len(lock_relatives) == 4
    for relative in lock_relatives:
        assert (meipass / relative).is_file(), relative
