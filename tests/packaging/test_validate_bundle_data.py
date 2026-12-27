from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

import spec_data

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_validator():
    path = REPO_ROOT / "build" / "ci" / "validate_bundle_data.py"
    spec = importlib.util.spec_from_file_location("validate_bundle_data_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator = _load_validator()


def _make_complete_fake_bundle(scratch):
    bundle = scratch() / "REAL-Video-Enhancer"
    internal = bundle / "_internal"
    internal.mkdir(parents=True)

    for source, dest in spec_data.collect_app_data(REPO_ROOT):
        target_dir = internal / dest
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_dir / Path(source).name)

    toolkit_root = scratch() / "toolkit_site"
    package = toolkit_root / "sli_ui_toolkit"
    icons = package / "resources" / "assets" / "icons"
    shaders = package / "ui" / "widgets" / "composite" / "gpu_fill" / "shaders"
    (icons / "dark").mkdir(parents=True)
    shaders.mkdir(parents=True)
    (icons / "home.svg").write_text("<svg/>", encoding="utf-8")
    (icons / "dark" / "play.svg").write_text("<svg/>", encoding="utf-8")
    (shaders / "fill.vert.qsb").write_bytes(b"shader")

    for source, dest in spec_data.collect_toolkit_data(toolkit_root):
        target_dir = internal / dest
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_dir / Path(source).name)

    return bundle, toolkit_root


def test_complete_fake_bundle_is_accepted(scratch):
    bundle, toolkit_root = _make_complete_fake_bundle(scratch)
    assert validator.validate_bundle(bundle, repo_root=REPO_ROOT, toolkit_root=toolkit_root) == []


def test_bundle_roots_support_macos_app_layout(scratch):
    bundle, toolkit_root = _make_complete_fake_bundle(scratch)
    frameworks = bundle / "Contents" / "Frameworks"
    frameworks.mkdir(parents=True)
    shutil.move(str(bundle / "_internal"), str(frameworks / "_internal"))
    assert validator.validate_bundle(bundle, repo_root=REPO_ROOT, toolkit_root=toolkit_root) == []


@pytest.mark.parametrize(
    "category,relative",
    [
        ("shaders", "src/preview/widgets/shaders/hud.frag.qsb"),
        ("fonts", "src/ui/text/fonts/FiraMono-Medium.ttf"),
        ("tiles", "src/resources/tiles/interp.webp"),
        ("i18n_packs", "src/ui/text/i18n_packs/en/ui/rve_settings.json"),
        ("themes", "src/ui/theme/themes.json"),
        ("changelog", "CHANGELOG.md"),
        ("toolkit_icons", "sli_ui_toolkit/resources/assets/icons/home.svg"),
        (
            "toolkit_shaders",
            "sli_ui_toolkit/ui/widgets/composite/gpu_fill/shaders/fill.vert.qsb",
        ),
    ],
)
def test_missing_required_data_rejects_bundle(scratch, category, relative):
    bundle, toolkit_root = _make_complete_fake_bundle(scratch)
    target = bundle / "_internal" / relative
    assert target.is_file(), relative
    target.unlink()
    problems = validator.validate_bundle(bundle, repo_root=REPO_ROOT, toolkit_root=toolkit_root)
    assert problems, f"missing {relative} was accepted"
    assert any(category in problem for problem in problems), problems


def test_missing_bundle_directory_is_rejected(scratch):
    missing = scratch() / "does-not-exist"
    problems = validator.validate_bundle(
        missing, repo_root=REPO_ROOT, toolkit_root=scratch() / "toolkit"
    )
    assert problems and "not found" in problems[0]


def test_validator_cli_exit_codes(scratch):
    bundle, toolkit_root = _make_complete_fake_bundle(scratch)
    ok_args = [
        "--bundle",
        str(bundle),
        "--repo-root",
        str(REPO_ROOT),
        "--toolkit-root",
        str(toolkit_root),
    ]
    assert validator.main(ok_args) == 0
    (bundle / "_internal" / "src" / "resources" / "tiles" / "interp.webp").unlink()
    assert validator.main(ok_args) == 1
