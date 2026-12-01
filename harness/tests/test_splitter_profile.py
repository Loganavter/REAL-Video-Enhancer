"""Offline splitter profile: synthetic logs, fixture not a measurement.

Every number below is deliberately fake (1.0, 60.0, 9999.0 ms ...) so nobody can quote a fixture as a
finding. The tool reads text logs and aggregates `splitter: round=... step=... stage=... ms=...`
lines; it never boots the app, takes the GPU lock, or drags a splitter. The medians-of-rounds-2+
rule mirrors the real measurement's warm-up caution (the first gesture pays for cold fonts and the
tab's first paint, so it is a smoke test, not a sample of the steady state).

This file pins the OFFLINE instrument only. The live stage lines the instrument reads do not exist in
the app yet; adding them is a supervisor instrumentation request recorded in DONE.md.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness" / "scripts"))

import seek_e1_report  # noqa: E402
import splitter_profile  # noqa: E402

#: Deliberately fake fixture stages (fixture, not a measurement).
_STAGE_NAMES = ("event_delivery", "splitter_geometry", "column_width_write",
                "ribbon_reflow", "repaint", "settings_write", "step_total")


def _step(round_no, step, *, arm=None, event_delivery=1.0, splitter_geometry=2.0,
          column_width_write=3.0, ribbon_reflow=4.0, repaint=5.0, settings_write=6.0,
          step_total=21.0):
    """One fully staged step; the part stages sum to 21 and the total is 21 (fixture, not a measurement)."""
    values = dict(event_delivery=event_delivery, splitter_geometry=splitter_geometry,
                  column_width_write=column_width_write, ribbon_reflow=ribbon_reflow,
                  repaint=repaint, settings_write=settings_write, step_total=step_total)
    suffix = "" if arm is None else f" arm={arm}"
    return [f"splitter: round={round_no} step={step} stage={name} ms={values[name]:.3f}{suffix}\n"
            for name in _STAGE_NAMES]


def _log(tmp_path, lines, name="gesture.txt"):
    path = tmp_path / name
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_reuses_shared_aggregation_helpers_not_a_second_implementation():
    assert splitter_profile.seek_e1_report is seek_e1_report
    assert splitter_profile._stats is seek_e1_report._stats
    assert splitter_profile._fmt is seek_e1_report._fmt


def test_round_one_is_warm_up_and_excluded_from_statistics(tmp_path):
    # r1's 9999 ms is an obvious warm-up outlier; it must not touch any statistic.
    lines = ["# fixture, not a measurement\n", "some unrelated app log line\n"]
    lines += _step(1, 0, column_width_write=9999.0, step_total=9999.0)
    lines += _step(2, 0, column_width_write=11.0)
    lines += _step(3, 0, column_width_write=33.0)
    path = _log(tmp_path, lines)

    report, errors = splitter_profile.build_report(path)
    assert errors == []
    assert report["n_rounds"] == 3
    assert report["n_median_rounds"] == 2
    assert report["excluded_round"] == 1
    assert report["n_steps"] == 3
    assert report["n_median_steps"] == 2
    assert report["stages"]["column_width_write"] == {"median": 22.0, "min": 11.0, "max": 33.0, "n": 2}

    text = splitter_profile.render_text(report, path)
    assert "NOT A NEW MEASUREMENT" in text
    assert "round 1 is warm-up and excluded" in text


def test_median_min_max_of_each_stage(tmp_path):
    lines = []
    for step, repaint in ((0, 10.0), (1, 20.0), (2, 30.0)):
        lines += _step(2, step, repaint=repaint)
    report, errors = splitter_profile.build_report(_log(tmp_path, lines))
    assert errors == []
    assert report["stages"]["repaint"] == {"median": 20.0, "min": 10.0, "max": 30.0, "n": 3}
    assert report["stages"]["event_delivery"] == {"median": 1.0, "min": 1.0, "max": 1.0, "n": 3}
    assert report["stages"]["step_total"] == {"median": 21.0, "min": 21.0, "max": 21.0, "n": 3}


def test_dominant_stage_hint_is_labelled_and_uses_step_total(tmp_path):
    # repaint is 60 of the 100 ms step (fixture, not a measurement); every other stage is tiny.
    path = _log(tmp_path, _step(2, 0, repaint=60.0, step_total=100.0))
    report, errors = splitter_profile.build_report(path)
    assert errors == []
    hint = report["dominant_stage"]
    assert hint["stage"] == "repaint"
    assert hint["share_of"] == "step_total"
    assert hint["median_share"] == pytest.approx(0.6)
    assert "NOT a claim about the app" in hint["note"]
    text = splitter_profile.render_text(report, path)
    assert "dominant_stage: repaint" in text
    assert "NOT a claim about the app" in text


def test_malformed_line_fails_closed_naming_file_and_line(tmp_path, capsys):
    path = _log(tmp_path, _step(2, 0) + ["splitter: round=2 step=1 stage=repaint ms=oops\n"])
    code = splitter_profile.main(["--log", str(path)])
    assert code == 2
    err = capsys.readouterr().err
    assert str(path) in err
    assert "malformed line" in err
    assert ":8" in err  # the 7 good lines are 1..7; the bad one is 8


def test_unknown_stage_fails_closed(tmp_path, capsys):
    path = _log(tmp_path, ["splitter: round=2 step=0 stage=bogus ms=5.000\n"])
    code = splitter_profile.main(["--log", str(path)])
    assert code == 2
    err = capsys.readouterr().err
    assert "unknown stage" in err
    assert "bogus" in err


def test_unmatched_step_without_total_fails_closed(tmp_path, capsys):
    lines = [line for line in _step(2, 0) if "stage=step_total" not in line]
    path = _log(tmp_path, lines)
    code = splitter_profile.main(["--log", str(path)])
    assert code == 2
    err = capsys.readouterr().err
    assert "unmatched step" in err
    assert "round=2 step=0" in err
    assert "step_total" in err


def test_empty_corpus_fails_closed_naming_the_file(tmp_path, capsys):
    path = _log(tmp_path, ["# fixture, not a measurement\n", "no splitter lines here\n"])
    code = splitter_profile.main(["--log", str(path)])
    assert code == 2
    err = capsys.readouterr().err
    assert str(path) in err
    assert "no splitter stage lines" in err


def test_only_round_one_fails_closed_never_an_empty_table(tmp_path, capsys):
    path = _log(tmp_path, _step(1, 0))
    code = splitter_profile.main(["--log", str(path)])
    assert code == 2
    err = capsys.readouterr().err
    assert "round 1" in err
    assert capsys.readouterr().out == ""


def test_missing_log_fails_closed(tmp_path, capsys):
    path = tmp_path / "absent.txt"
    code = splitter_profile.main(["--log", str(path)])
    assert code == 2
    assert "no log file" in capsys.readouterr().err


def test_json_and_out_write_the_same_report(tmp_path, capsys):
    path = _log(tmp_path, _step(2, 0, arm="base"))
    out = tmp_path / "report.json"
    code = splitter_profile.main(["--log", str(path), "--json", "--out", str(out)])
    assert code == 0
    stdout = capsys.readouterr().out
    parsed = json.loads(stdout)
    assert parsed["kind"] == "splitter-log-aggregates-not-a-measurement"
    assert parsed["n_rounds"] == 1
    assert parsed["n_median_rounds"] == 1
    assert parsed["excluded_round"] == 1
    assert parsed["n_steps"] == 1
    assert parsed["stages"]["repaint"] == {"median": 5.0, "min": 5.0, "max": 5.0, "n": 1}
    assert parsed["dominant_stage"]["stage"] == "settings_write"  # 6 of 21, the largest share
    assert parsed["arms"]["base"]["n_steps"] == 1
    assert out.read_text(encoding="utf-8").strip() == stdout.strip()
