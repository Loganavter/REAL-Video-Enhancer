"""A damaged `settings.txt` must not silently become the defaults, and a value must not vanish on the next write.

Measured against the real `Settings` class with files in `tmp_path`:

* a ZERO-length `settings.txt` loaded as every default with no flag, and the first `writeSetting` then persisted those
  defaults over the user's file;
* a truncated value (`video_encoder_speed,slo`) was kept in memory and silently dropped by `writeOutCurrentSettings`,
  so the NEXT launch read a default - the visible reset happened one step after the damage;
* a line with no comma (`encoder`) read as key `encoder` with value `""`, which the command then carried as `-c:v ""`;
* the atomic replace fsynced neither the temporary nor the directory and kept no previous copy, so a crash that lost
  the temporary's data left a zero-length file - the first mechanism.

Two things this file deliberately does NOT ask for: the file format stays `key,value` (first comma partitions), and a
file the store cannot READ is still never rewritten (settings audit 2026-11-27, F9). Recovery only ever reads the
`.bak` copy into memory; the next ordinary write is what puts a usable file back.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The repo root and `backend/` are on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.src.*` does not build its own path any more.

from src.models import VideoEncoderCatalog  # noqa: E402
from src.ui.settings import settings_store
from src.ui.settings.settings_store import Settings  # noqa: E402


def make(tmp_path):
    """The store over `tmp_path`, with the output folder fixed instead of inherited from the machine."""
    return Settings(
        settings_file=str(tmp_path / "settings.txt"),
        default_output_folder="/fixed/Videos",
    )


def read(tmp_path) -> str:
    return (tmp_path / "settings.txt").read_text(encoding="utf-8")


def values(path: Path) -> dict[str, str]:
    """The `key,value` pairs in `path`, partitioned on the first comma exactly as the store reads them."""
    pairs: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(",")
        if key:
            pairs[key] = value
    return pairs


# --- the zero-length file: recover the previous copy instead of writing defaults over the user's data -----------------

def test_a_zero_length_file_recovers_the_previous_values_from_the_backup(tmp_path):
    """A crash that loses the temporary leaves an empty file; the copy taken before the last replace is the way back."""
    settings = make(tmp_path)
    settings.writeSetting("precision", "float32")
    settings.writeSetting("quality_preset", "fast")  # the backup holds the content BEFORE this write
    path = tmp_path / "settings.txt"
    backup = tmp_path / "settings.txt.bak"
    path.write_bytes(b"")

    reread = make(tmp_path)

    assert reread.settings["precision"] == "float32"
    assert reread.settings["quality_preset"] == "best", "the backup predates the last write and must be read as such"
    assert reread.settings["encoder"] == "libx264"
    assert reread.recoveredFromBackup == str(backup), "the recovery was not recorded"
    assert path.read_bytes() == b"", "a read path must not rewrite the file it could not use"

    # The next ordinary write puts the recovered values back on disk - the file and memory agree again.
    reread.writeSetting("encoder", "libx265")
    restored = values(path)
    assert restored["precision"] == "float32"
    assert restored["quality_preset"] == "best"
    assert restored["encoder"] == "libx265"


def test_a_missing_file_recovers_from_the_backup(tmp_path):
    """The file is gone (a crash between two window writes, a cleanup script); the previous copy still answers."""
    settings = make(tmp_path)
    settings.writeSetting("precision", "float32")
    settings.writeSetting("encoder", "libx265")
    path = tmp_path / "settings.txt"
    backup = tmp_path / "settings.txt.bak"
    path.unlink()

    reread = make(tmp_path)

    assert reread.settings["precision"] == "float32"
    assert reread.recoveredFromBackup == str(backup)
    assert path.exists() is False, "a read path never invents a file it did not read"


def test_a_zero_length_file_without_a_backup_keeps_the_defaults_and_is_not_rewritten(tmp_path):
    """The genuinely first run stays as it was: defaults in memory, no file invented, no damage recorded."""
    path = tmp_path / "settings.txt"
    path.write_bytes(b"")

    settings = make(tmp_path)

    assert path.read_bytes() == b"", "there is no previous copy to recover, so the file is not ours to replace"
    assert settings.settings == settings.defaultSettings
    assert settings.recoveredFromBackup is None


def test_a_first_run_without_a_backup_still_writes_the_defaults(tmp_path):
    """The behaviour a genuine first launch relies on: no file, no copy, so the defaults are written."""
    settings = make(tmp_path)

    written = values(tmp_path / "settings.txt")
    assert written == settings.defaultSettings
    assert settings.recoveredFromBackup is None
    assert settings.readError is None


# --- a value the store cannot keep must be the default in memory AND on disk, never silently dropped ----------------

def test_a_value_outside_the_domain_reads_as_that_keys_default_and_is_reported(tmp_path):
    """`video_encoder_speed,slo` was kept in memory and dropped by the next write; the launch after that read a
    default. Memory must not hold a value the writer will refuse."""
    path = tmp_path / "settings.txt"
    path.write_text(
        "precision,int4\n"
        "video_encoder_speed,slo\n"
        "encoder,libx265\n",
        encoding="utf-8",
    )
    payload = path.read_bytes()

    settings = make(tmp_path)

    assert settings.settings["precision"] == "auto"
    assert settings.settings["video_encoder_speed"] == "medium"
    assert settings.settings["encoder"] == "libx265", "a value inside the domain is kept"
    assert {"precision", "video_encoder_speed"} <= settings.invalidValues, settings.invalidValues
    assert "encoder" not in settings.invalidValues
    assert path.read_bytes() == payload, "reading a damaged value must not rewrite the file"

    # The next ordinary write stores the default, so the file and memory say the same thing.
    settings.writeSetting("video_quality", "High")
    written = values(path)
    assert written["precision"] == "auto"
    assert written["video_encoder_speed"] == "medium"


def test_every_stored_encoder_speed_token_is_written_and_read_back(tmp_path):
    """The domain is `VideoEncoderCatalog.stored_values()`: a preset valid for another codec is not a misfit."""
    domain = VideoEncoderCatalog.stored_values()
    settings = make(tmp_path)
    assert set(domain) <= set(settings.allowedSettings["video_encoder_speed"])

    for token in domain:
        settings.writeSetting("video_encoder_speed", token)
        assert f"video_encoder_speed,{token}\n" in read(tmp_path), f"{token!r} was dropped by the writer"
        assert make(tmp_path).settings["video_encoder_speed"] == token, f"{token!r} did not survive a re-read"


def test_a_line_without_a_comma_cannot_produce_an_empty_encoder(tmp_path):
    """`encoder` with no comma partitioned to value `""`, and the command then carried `-c:v ""`."""
    path = tmp_path / "settings.txt"
    path.write_text("encoder\nprecision,float32\n", encoding="utf-8")

    settings = make(tmp_path)

    assert settings.settings["encoder"] == "libx264"
    assert settings.settings["precision"] == "float32"
    assert "encoder" in settings.invalidValues

    settings.writeSetting("precision", "float32")
    assert "encoder,libx264\n" in read(tmp_path), "the blank encoder must not reach the file"


# --- durability: a flushed temporary, a synced directory and a previous copy ---------------------------------------

def test_a_successful_write_leaves_a_parsable_backup_and_a_complete_file(tmp_path):
    """The copy is taken from the LIVE file, before the replace, so the previous good content survives every write."""
    settings = make(tmp_path)
    backup = tmp_path / "settings.txt.bak"
    assert not backup.exists(), "a first run has no previous copy to keep"

    settings.writeSetting("precision", "float32")

    assert backup.exists(), "a successful write keeps the previous content"
    previous = values(backup)
    assert previous["precision"] == "auto", "the backup is what the file held BEFORE this write"
    current = values(tmp_path / "settings.txt")
    assert current["precision"] == "float32"
    for key in settings.defaultSettings:
        assert key in current, f"the write left {key} out of a complete file"
    assert not (tmp_path / "settings.txt.tmp").exists()


def test_the_write_is_flushed_and_the_directory_synced(tmp_path, monkeypatch):
    """The temporary's data must reach the disk before the replace, and the rename must be durable after it."""
    synced: list[int] = []
    real_fsync = settings_store.os.fsync
    monkeypatch.setattr(
        settings_store.os,
        "fsync",
        lambda descriptor: (synced.append(descriptor), real_fsync(descriptor))[1],
    )
    settings = make(tmp_path)
    synced.clear()

    settings.writeSetting("precision", "float32")

    assert len(synced) >= 2, f"fsync ran {len(synced)} time(s); the temporary and the directory each need one"


def test_a_failed_write_leaves_the_previous_file_intact(tmp_path):
    """A write that cannot produce its temporary must not damage the file that is already there."""
    settings = make(tmp_path)
    settings.writeSetting("precision", "float32")
    before = read(tmp_path)
    temporary = tmp_path / "settings.txt.tmp"
    temporary.mkdir()

    try:
        try:
            settings.writeSetting("precision", "float16")
        except OSError:
            pass
        else:  # pragma: no cover - the directory above makes `open(..., "w")` fail on every platform we run
            raise AssertionError("a write through a directory temporary was expected to fail")
    finally:
        temporary.rmdir()

    assert read(tmp_path) == before, "the previous file is the user's only copy"


# --- the 2026-11-27 contract still holds ---------------------------------------------------------------------------

def test_an_unknown_key_is_ignored_and_never_written(tmp_path):
    """A newer build's line is context, never corruption: it is ignored and the file is left alone on read."""
    settings = make(tmp_path)
    settings.writeSetting("precision", "float32")
    path = tmp_path / "settings.txt"
    path.write_text(read(tmp_path) + "from_the_future,1\n", encoding="utf-8")
    payload = path.read_bytes()

    reread = make(tmp_path)

    assert "from_the_future" not in reread.settings
    assert reread.ignoredKeys == {"from_the_future"}
    assert path.read_bytes() == payload, "the file belongs to whoever wrote it, not to this key list"

    reread.writeSetting("quality_preset", "fast")
    assert "from_the_future" not in read(tmp_path)
    assert "precision,float32" in read(tmp_path)


def test_an_unreadable_file_is_not_rewritten(tmp_path):
    """F9: a decode failure keeps the defaults, names the class and leaves the bytes alone - with no backup either.

    The payload is undecodable in the platform's own codec, not only in UTF-8: the store opens the file in TEXT mode,
    so its decoder is the locale's (`cp1251` on a Russian Windows, `utf-8` here). `0x81`/`0x98` are undefined in every
    single-byte Windows page and in the UTF-8/932/936 pages, so the file is genuinely unreadable where the test runs.
    """
    path = tmp_path / "settings.txt"
    payload = b"precision,float32\n\x81\x98 not decodable\n"
    path.write_bytes(payload)

    settings = make(tmp_path)

    assert path.read_bytes() == payload, "the unreadable file is the user's only copy"
    assert settings.readError == "UnicodeDecodeError"
    assert settings.settings == settings.defaultSettings
    assert not (tmp_path / "settings.txt.tmp").exists()
