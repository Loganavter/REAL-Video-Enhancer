"""The renderer's picture names: `<output>.srcpts`, one SOURCE time per OUTPUT frame.

Why this exists (2026-11-27): the export is CFR, so a source gap is filled with copies of the previous picture
(493 source pictures -> 495 output pictures on the user's clip). The file's own PTS is then the muxer's 24 fps grid,
not the source moment the picture carries, and the compare's source half is named by the source's PTS - at the gap the
two names drifted two frames apart and the pair was refused, which read as "the last frame has no source".

The renderer records the answer while it writes (duplicates included) and the tail and the finished-file decoder read
it. These rows pin the format and the readers' fallback, which is the part that must never invent a name.
"""

from __future__ import annotations

import pytest

from src.preview.transport.frame_names import SIDECAR_SUFFIX, names_path, read_names, write_names


@pytest.fixture(autouse=True)
def _sidecars_live_in_the_tmp_service_folder(tmp_path, monkeypatch):
    """The sidecar lives in the service reports folder, never beside the test's fake output."""
    from src import sidecar_paths

    monkeypatch.setattr(sidecar_paths, "REPORTS_PATH", str(tmp_path / "reports"))


def test_the_sidecar_lives_in_the_service_folder_and_round_trips(tmp_path):
    output = str(tmp_path / "clip.mkv")
    path = write_names(output, [0.0, 0.042, 20.520833, 20.520833, 20.604167])
    assert path == names_path(output) and path.endswith(SIDECAR_SUFFIX)
    assert not (tmp_path / "clip.mkv.srcpts").exists(), "the sidecar leaked beside the output"
    assert read_names(output) == pytest.approx([0.0, 0.042, 20.520833, 20.520833, 20.604167])


def test_a_held_picture_keeps_the_time_of_the_picture_it_holds(tmp_path):
    """The two extra output pictures of the user's clip duplicate the source frame before its gap: same name, twice."""
    output = str(tmp_path / "clip.mkv")
    write_names(output, [20.479167, 20.604000, 20.604000])
    names = read_names(output)
    assert names[-1] == names[-2] == pytest.approx(20.604), (
        "a duplicate carries the source time it duplicates, not the muxer's grid")


def test_no_sidecar_is_not_an_error(tmp_path):
    missing = str(tmp_path / "nothing.mkv")
    assert read_names(missing) is None
    assert read_names("") is None
    assert write_names(str(tmp_path / "empty.mkv"), []) is None, "an empty list writes no file"


def test_sidecar_naming_preserves_the_legacy_hash_and_uses_call_time_env(tmp_path, monkeypatch):
    """W2: sidecar_paths delegates to app_paths without changing the normcase(abspath)/sha1[:8] naming."""
    import hashlib
    import os

    from src import app_paths, sidecar_paths

    outputs = ["/out/clip.mkv", "/other/clip.mkv", "/out/renamed.mkv", "relative.mkv"]
    names = {}
    for output in outputs:
        absolute = os.path.normcase(os.path.abspath(output))
        stem = os.path.splitext(os.path.basename(absolute))[0] or "output"
        digest = hashlib.sha1(absolute.encode("utf-8")).hexdigest()[:8]
        report = sidecar_paths.report_path_for_output(output)
        srcpts = sidecar_paths.srcpts_path_for_output(output)
        assert os.path.basename(report) == f"{stem}-{digest}.report.json"
        assert os.path.basename(srcpts) == f"{stem}-{digest}.srcpts"
        names[output] = (report, srcpts)

    assert os.path.basename(names["/out/clip.mkv"][0]) != os.path.basename(
        names["/other/clip.mkv"][0]), "same stem in different dirs must not collide"

    # Undo the fixture's REPORTS_PATH override to prove the call-time app_paths delegation.
    monkeypatch.setattr(sidecar_paths, "REPORTS_PATH", sidecar_paths._DEFAULT_REPORTS_PATH)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("RVE_CACHE_ROOT", raising=False)
    for output in outputs:
        assert sidecar_paths.report_path_for_output(output) == app_paths.sidecar_report_path(output)
        assert sidecar_paths.srcpts_path_for_output(output) == app_paths.sidecar_srcpts_path(output)
    assert os.path.dirname(sidecar_paths.report_path_for_output("/out/clip.mkv")) == str(
        tmp_path / "xdg" / "real-video-enhancer" / "reports")

    explicit = tmp_path / "explicit-root"
    monkeypatch.setenv("RVE_CACHE_ROOT", str(explicit))
    assert sidecar_paths.report_path_for_output("/out/clip.mkv") == (
        str(explicit / "reports" / os.path.basename(names["/out/clip.mkv"][0])))


def test_a_still_writing_list_is_read_as_far_as_it_goes(tmp_path):
    output = str(tmp_path / "clip.mkv")
    write_names(output, [0.0, 0.042])
    names = read_names(output)
    assert names == pytest.approx([0.0, 0.042]), (
        "the tail reads what exists and names the rest by the container's PTS")


def test_the_tail_names_an_output_picture_by_the_renderers_time(tmp_path):
    """The tail's own lookup: the list wins for the frames it covers, the container's PTS past its end."""
    from src.preview.transport.tail import TailReader

    output = str(tmp_path / "clip.mkv")
    write_names(output, [0.0, 0.042, 20.604])
    reader = TailReader.__new__(TailReader)          # no Qt, no container: the lookup is all this row needs
    reader._path = output
    reader._names = None

    assert reader._name_for(2) == pytest.approx(20.604)
    assert reader._name_for(3) is None, "past the list the caller keeps the container's own PTS"

    # The renderer flushes a line per QUEUED picture: the list growing under the reader must be picked up.
    write_names(output, [0.0, 0.042, 20.604, 20.479])
    assert reader._name_for(3) == pytest.approx(20.479), "a name written since the last read is used"
