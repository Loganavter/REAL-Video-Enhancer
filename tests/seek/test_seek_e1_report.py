"""Offline E1 report: synthetic logs, fixture not a measurement.

Every number below is deliberately fake (11.0, 22.0, 9999.0 ms ...) so nobody can quote a fixture
as a finding. The tool reads text logs and aggregates `seek_profile` rows; it never boots the app,
takes the GPU lock, or runs a seek. The medians-of-rounds-2+ rule mirrors the real measurement's
warm-up caution (`harness/model/esrgan-compact/pages/int8-calib-seq.txt`: the first seconds can be a fade).
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness" / "scripts"))

import seek_e1_report  # noqa: E402
import seek_profile  # noqa: E402


def _seek(gen, press, ts, turnaround, pickup_wall, reader, decode, bytes_, model, publish,
          backend_total=105.0):
    """One pane decide + close and one backend served line, with obviously fake stage numbers."""
    pane = (f"preview: seek decide press={press} route=display target_s=1.000 target_frame=10 "
            f"produced=0.500 generation={gen} ts={ts:.4f}\n"
            f"preview: seek turnaround_ms={turnaround:.1f} target_frame=10 press={press} "
            f"target_gen={gen} landed_gen={gen} ts={ts + turnaround / 1000.0:.4f}\n")
    stages = (f"reader={reader:.1f}ms decode={decode:.1f}ms bytes={bytes_:.1f}ms "
              f"model={model:.1f}ms publish={publish:.1f}ms")
    if backend_total is not None:
        stages += f" backend_total={backend_total:.1f}ms"
    backend = (f"seek: displayed the frame at 1.000s (generation {gen}, not written to the export); "
               f"stages {stages} pickup_wall={pickup_wall:.4f}\n")
    return pane, backend


def _pair(tmp_path, arm, round_no, panes, backends):
    pane = tmp_path / f"{arm}_r{round_no}_pane.txt"
    backend = tmp_path / f"{arm}_r{round_no}_backend.txt"
    pane.write_text("".join(panes), encoding="utf-8")
    backend.write_text("".join(backends), encoding="utf-8")
    return pane, backend


def test_uses_the_shared_parser_and_join_not_a_second_implementation():
    assert seek_e1_report.seek_profile is seek_profile
    assert seek_e1_report.seek_profile.join is seek_profile.join


def test_round_one_is_warm_up_and_excluded_from_statistics(tmp_path):
    # r1's decode=9999 is an obvious warm-up outlier; it must not touch any statistic.
    p1, b1 = _seek(3, 7, 1000.0, 500.0, 1000.05, reader=111.0, decode=9999.0,
                   bytes_=2.0, model=33.0, publish=4.0, backend_total=10149.0)
    p2, b2 = _seek(4, 7, 1010.0, 500.0, 1010.05, reader=11.0, decode=22.0,
                   bytes_=2.0, model=33.0, publish=4.0, backend_total=72.0)
    p3, b3 = _seek(5, 7, 1020.0, 500.0, 1020.05, reader=11.0, decode=44.0,
                   bytes_=2.0, model=33.0, publish=4.0, backend_total=94.0)
    for round_no, (pane, backend) in enumerate(((p1, b1), (p2, b2), (p3, b3)), start=1):
        _pair(tmp_path, "base", round_no, [pane], [backend])

    report, errors = seek_e1_report.build_report(tmp_path)
    assert errors == []
    assert report["n_rounds"] == 3
    assert report["n_median_rounds"] == 2
    assert report["n_rows"] == 3
    assert report["n_median_rows"] == 2
    assert report["excluded_round"] == 1
    assert report["stages"]["decode"] == {"median": 33.0, "min": 22.0, "max": 44.0, "n": 2}
    assert report["stages"]["model"] == {"median": 33.0, "min": 33.0, "max": 33.0, "n": 2}
    assert report["stages"]["reader"] == {"median": 11.0, "min": 11.0, "max": 11.0, "n": 2}

    text = seek_e1_report.render_text(report, tmp_path)
    assert "NOT A NEW MEASUREMENT" in text
    assert "round 1 is warm-up and excluded" in text


def test_median_min_max_of_each_stage(tmp_path):
    panes, backends = [], []
    for gen, decode, pickup_delta in ((3, 22.0, 0.05), (4, 44.0, 0.10), (5, 66.0, 0.15)):
        p, b = _seek(gen, 7, 1000.0 + gen, 500.0, 1000.0 + gen + pickup_delta,
                     reader=11.0, decode=decode, bytes_=2.0, model=33.0, publish=4.0,
                     backend_total=50.0 + decode)
        panes.append(p)
        backends.append(b)
    _pair(tmp_path, "base", 2, panes, backends)

    report, errors = seek_e1_report.build_report(tmp_path)
    assert errors == []
    assert report["stages"]["decode"] == {"median": 44.0, "min": 22.0, "max": 66.0, "n": 3}
    assert report["stages"]["press_to_pickup_ms"]["median"] == pytest.approx(100.0)
    assert report["stages"]["turnaround_ms"] == {"median": 500.0, "min": 500.0, "max": 500.0, "n": 3}


def test_dominant_stage_hint_is_labelled_and_uses_backend_total(tmp_path):
    p, b = _seek(3, 7, 1000.0, 500.0, 1000.05, reader=11.0, decode=55.0,
                 bytes_=2.0, model=33.0, publish=4.0, backend_total=105.0)
    _pair(tmp_path, "base", 2, [p], [b])

    report, errors = seek_e1_report.build_report(tmp_path)
    assert errors == []
    hint = report["dominant_stage"]
    assert hint["stage"] == "decode"
    assert hint["share_of"] == "backend_total"
    assert hint["median_share"] == pytest.approx(55.0 / 105.0)
    assert "NOT a claim about the app" in hint["note"]
    text = seek_e1_report.render_text(report, tmp_path)
    assert "dominant_stage: decode" in text
    assert "NOT a claim about the app" in text


def test_dominant_stage_falls_back_to_turnaround_when_backend_total_missing(tmp_path):
    # Backend lines exist (so no fail-closed), but carry no backend_total anywhere.
    p, b = _seek(3, 7, 1000.0, 500.0, 1000.45, reader=5.0, decode=6.0,
                 bytes_=1.0, model=7.0, publish=2.0, backend_total=None)
    _pair(tmp_path, "base", 2, [p], [b])

    report, errors = seek_e1_report.build_report(tmp_path)
    assert errors == []
    assert report["stages"]["backend_total"] is None
    hint = report["dominant_stage"]
    assert hint["share_of"] == "turnaround_ms"
    assert hint["stage"] == "press_to_pickup_ms"  # 450 of the 500 ms turnaround
    assert hint["median_share"] == pytest.approx(450.0 / 500.0)


def test_unmatched_generations_are_reported_never_dropped(tmp_path):
    # Gen 7 is a tail decide; gen 8 was served but nobody closed a press. Both rows survive the join.
    pane = ("preview: seek decide press=9 route=tail target_s=1.000 generation=7 ts=1000.000\n")
    backend = ("seek: displayed the frame at 2.000s (generation 8, not written to the export); "
               "stages reader=11.0ms decode=22.0ms model=33.0ms backend_total=66.0ms "
               "pickup_wall=1010.050\n")
    _pair(tmp_path, "base", 2, [pane], [backend])

    report, errors = seek_e1_report.build_report(tmp_path)
    assert errors == []
    assert report["n_rows"] == 2  # unmatched rows still counted
    assert report["unmatched"] == [
        {"arm": "base", "round": 2, "generation": 7, "missing": ["backend", "close"]},
        {"arm": "base", "round": 2, "generation": 8, "missing": ["decide", "close"]},
    ]
    text = seek_e1_report.render_text(report, tmp_path)
    assert "unmatched generations (2, reported never dropped)" in text
    assert "gen=7 missing=backend,close" in text
    assert "gen=8 missing=decide,close" in text


def test_empty_corpus_fails_closed_naming_the_directory(tmp_path, capsys):
    code = seek_e1_report.main(["--runs", str(tmp_path)])
    assert code == 2
    err = capsys.readouterr().err
    assert str(tmp_path) in err
    assert "no paired logs" in err


def test_missing_partner_fails_closed_naming_both_files(tmp_path, capsys):
    pane = tmp_path / "base_r1_pane.txt"
    pane.write_text("preview: seek decide press=7 generation=3 ts=1000.000\n", encoding="utf-8")

    code = seek_e1_report.main(["--runs", str(tmp_path)])
    assert code == 2
    err = capsys.readouterr().err
    assert str(pane) in err
    assert str(tmp_path / "base_r1_backend.txt") in err
    assert "missing partner" in err


def test_pane_seeks_without_backend_lines_fails_closed_naming_both_files(tmp_path, capsys):
    pane = tmp_path / "base_r2_pane.txt"
    pane.write_text("preview: seek decide press=7 generation=3 ts=1000.000\n", encoding="utf-8")
    backend = tmp_path / "base_r2_backend.txt"
    backend.write_text("nothing about seeks here\n", encoding="utf-8")

    code = seek_e1_report.main(["--runs", str(tmp_path)])
    assert code == 2
    err = capsys.readouterr().err
    assert str(pane) in err
    assert str(backend) in err
    assert "pane seeks with no backend lines" in err


def test_json_and_out_write_the_same_report(tmp_path, capsys):
    p, b = _seek(3, 7, 1000.0, 500.0, 1000.05, reader=11.0, decode=22.0,
                 bytes_=2.0, model=33.0, publish=4.0, backend_total=72.0)
    _pair(tmp_path, "base", 2, [p], [b])
    out = tmp_path / "report.json"

    code = seek_e1_report.main(["--runs", str(tmp_path), "--json", "--out", str(out)])
    assert code == 0
    stdout = capsys.readouterr().out
    parsed = json.loads(stdout)
    assert parsed["kind"] == "log_aggregates-not-a-measurement"
    assert parsed["stages"]["decode"]["median"] == 22.0
    assert out.read_text(encoding="utf-8").strip() == stdout.strip()
