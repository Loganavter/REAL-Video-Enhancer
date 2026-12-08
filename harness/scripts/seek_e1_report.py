#!/usr/bin/env python3
"""Offline E1 stage report: aggregate `seek_profile.py` rows over arm/round log pairs.

This tool READS TEXT LOGS ONLY. It does not boot the app, take a GPU lock, run a seek, or produce a
new measurement. Everything it prints is an aggregate of numbers somebody else already recorded; the
header says so on purpose, so a reader cannot mistake the table for a fresh run.

Input convention (pin it here so callers name files the same way every time):

    <runs_dir>/<arm>_r<round>_pane.txt       the pane's `preview: seek decide` / `seek turnaround_ms` lines
    <runs_dir>/<arm>_r<round>_backend.txt    the backend's `seek: displayed ... stages ...` lines

where `arm` is a short A/A or treatment label (`f14`, `near_key`, `mid_gop`, ...) and `round` is a
POSITIVE INTEGER (`r1`, `r2`, ...). Both halves of a pair must exist. A missing partner, an empty
corpus, or pane seeks whose backend half logged no seek is a hard error (exit 2) naming the exact
offending files -- never a pretty empty table.

Medians, minima and maxima are computed over ROUNDS 2 AND UP ONLY: round 1 is warm-up and excluded.
That exclusion is the same caution as `harness/model/esrgan-compact/pages/int8-calib-seq.txt`: the first
seconds of a session can be a fade (a cold reader, a not-yet-warm render), so a first draw is a
smoke test, not a sample of the steady state. Round 1 rows are still counted in `n_rows` and any
unmatched generations in them are still reported -- excluded from the statistic is not the same as
dropped from the record.

`dominant_stage` is a HINT from arithmetic on the aggregated logs. It is not a claim about the app,
not a verdict, and not a substitute for the decision the supervisor makes from a real, locked,
same-session measurement.

Usage:
    python3 harness/scripts/seek_e1_report.py --runs DIR [--json] [--out FILE]
Exit: 0 with a report, 2 with the exact offending names on stderr (fail closed).
"""

from __future__ import annotations

import argparse
import json
import os as _os
import pathlib
import re
import statistics
import sys

# Self-contained bootstrap, as in the sibling instruments: runnable by path from anywhere and
# importable as `harness.scripts.seek_e1_report`. Never re-implement the parse/join regexes here.
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_os.path.dirname(_HERE))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import seek_profile  # noqa: E402  (the one parser/join for both logs)

#: `<arm>_r<round>_pane.txt` / `<arm>_r<round>_backend.txt`; greedy arm keeps `_rN_` in a label intact.
_PAIR_NAME = re.compile(r"^(?P<arm>.+)_r(?P<round>[1-9]\d*)_(?P<side>pane|backend)\.txt$")

_STAGES = ("press_to_pickup_ms", "reader", "decode", "bytes", "model", "publish",
           "backend_total", "publish_to_paint_ms", "turnaround_ms")
_BACKEND_TOTAL = "backend_total"
_FALLBACK_TOTAL = "turnaround_ms"
# The stages that actually sum into each denominator. A pane-side wait is NOT a part of backend_total,
# so it must not compete for "dominant backend stage"; likewise a backend part is not a slice of the
# pane's whole turnaround. Round-1 rows are excluded here too.
_BACKEND_PARTS = ("reader", "decode", "bytes", "model", "publish")
_PANE_PARTS = ("press_to_pickup_ms", "publish_to_paint_ms")
_HINT_LABEL = "HINT ONLY - arithmetic on log aggregates; NOT a claim about the app"

_DISCLAIMER = (
    "# Seek E1 stage report - LOG AGGREGATES, NOT A NEW MEASUREMENT",
    "# Source: paired <arm>_r<round>_pane.txt + <arm>_r<round>_backend.txt logs (this tool reads text only).",
    "# Medians / min / max are over rounds >= 2 only; round 1 is warm-up and excluded from statistics.",
    "# dominant_stage is a hint from log arithmetic, not a claim about the app.",
)


def discover(runs_dir: pathlib.Path) -> tuple[dict[tuple[str, int], dict[str, pathlib.Path]], list[str]]:
    """Find paired logs. Return `{(arm, round): {'pane': Path, 'backend': Path}}` and exact-name errors."""
    pairs: dict[tuple[str, int], dict[str, pathlib.Path]] = {}
    errors: list[str] = []
    if not runs_dir.is_dir():
        return pairs, [f"seek_e1_report: no runs directory at {runs_dir}"]

    sides: dict[tuple[str, int], dict[str, pathlib.Path]] = {}
    for path in sorted(runs_dir.iterdir()):
        match = _PAIR_NAME.match(path.name)
        if match:
            key = (match.group("arm"), int(match.group("round")))
            sides.setdefault(key, {})[match.group("side")] = path

    if not sides:
        errors.append(
            f"seek_e1_report: no paired logs in {runs_dir} - expected "
            "<arm>_r<round>_pane.txt and <arm>_r<round>_backend.txt (round a positive integer)")
        return pairs, errors

    for (arm, round_no), found in sorted(sides.items()):
        missing = [side for side in ("pane", "backend") if side not in found]
        if missing:
            present = next(iter(found.values()))
            partner = runs_dir / f"{arm}_r{round_no}_{missing[0]}.txt"
            errors.append(
                f"seek_e1_report: unpaired log {present} - missing partner {partner}")
            continue
        pairs[(arm, round_no)] = found
    return pairs, errors


def collect(discovery: tuple[dict[tuple[str, int], dict[str, pathlib.Path]], list[str]]
            ) -> tuple[list[dict], list[str]]:
    """Join every discovered pair with `seek_profile`, annotating rows with `arm` and `round`.

    A pair whose pane logged seeks but whose backend logged none is an error naming both files; an
    empty pair (neither side logged a seek) is an error too. Neither becomes an empty table.
    """
    pairs, errors = discovery
    rows: list[dict] = []
    for (arm, round_no), paths in sorted(pairs.items()):
        pane_path, backend_path = paths["pane"], paths["backend"]
        pane_lines = pane_path.read_text(encoding="utf-8", errors="replace").splitlines()
        backend_lines = backend_path.read_text(encoding="utf-8", errors="replace").splitlines()
        decides, closes = seek_profile.parse_pane(pane_lines)
        backend = seek_profile.parse_backend(backend_lines)
        joined = seek_profile.join(decides, closes, backend)

        if (decides or closes) and not backend:
            errors.append(
                f"seek_e1_report: pane seeks with no backend lines: {pane_path} "
                f"({len(decides)} decide / {len(closes)} close) vs {backend_path}")
            continue
        if not joined:
            errors.append(
                f"seek_e1_report: no joined generations from {pane_path} and {backend_path} "
                "- neither side logged a seek")
            continue

        for row in joined:
            annotated = dict(row)
            annotated["arm"] = arm
            annotated["round"] = round_no
            rows.append(annotated)
    return rows, errors


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "n": len(values)}


def _stage_stats(rows: list[dict]) -> dict[str, dict | None]:
    return {name: _stats([row[name] for row in rows if row.get(name) is not None]) for name in _STAGES}


def _dominant_hint(rows: list[dict], stats: dict[str, dict | None]) -> dict:
    """Stage with the largest median share of backend_total (turnaround_ms if that total is absent)."""
    has_backend = bool(stats.get(_BACKEND_TOTAL))
    denominator = _BACKEND_TOTAL if has_backend else _FALLBACK_TOTAL
    parts = _BACKEND_PARTS if has_backend else _PANE_PARTS
    denom_stats = stats.get(denominator)
    if not denom_stats or denom_stats["median"] <= 0:
        return {"stage": None, "median_share": None, "share_of": denominator, "note": _HINT_LABEL}

    candidates: list[tuple[float, str]] = []
    for name in parts:
        own = stats.get(name)
        if not own or own["median"] <= 0:
            continue
        shares = [row[name] / row[denominator] for row in rows
                  if row.get(name) is not None and row.get(denominator) not in (None, 0)]
        if shares:
            candidates.append((statistics.median(shares), name))

    if not candidates:
        return {"stage": None, "median_share": None, "share_of": denominator, "note": _HINT_LABEL}
    share, name = max(candidates)
    return {"stage": name, "median_share": share, "share_of": denominator, "note": _HINT_LABEL}


def aggregate(rows: list[dict]) -> dict:
    """Aggregate all rows; statistics use rounds >= 2 only, other counts include every round."""
    median_rows = [row for row in rows if row["round"] >= 2]
    stages = _stage_stats(median_rows)

    per_arm: dict[str, dict] = {}
    for arm in sorted({row["arm"] for row in rows}):
        arm_rows = [row for row in median_rows if row["arm"] == arm]
        arm_stages = _stage_stats(arm_rows)
        per_arm[arm] = {
            "n_rows": len([row for row in rows if row["arm"] == arm]),
            "n_median_rows": len(arm_rows),
            "stages": arm_stages,
            "dominant_stage": _dominant_hint(arm_rows, arm_stages),
        }

    unmatched = [{"arm": row["arm"], "round": row["round"], "generation": row["generation"],
                  "missing": row["unmatched"]} for row in rows if row["unmatched"]]

    return {
        "kind": "log_aggregates-not-a-measurement",
        "n_rounds": len({row["round"] for row in rows}),
        "n_median_rounds": len({row["round"] for row in median_rows}),
        "excluded_round": 1,
        "n_rows": len(rows),
        "n_median_rows": len(median_rows),
        "stages": stages,
        "dominant_stage": _dominant_hint(median_rows, stages),
        "unmatched": unmatched,
        "arms": per_arm,
    }


def build_report(runs_dir: pathlib.Path) -> tuple[dict | None, list[str]]:
    """Discover, join and aggregate. On any fail-closed error the report is None."""
    rows, errors = collect(discover(runs_dir))
    if errors:
        return None, errors
    return aggregate(rows), []


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def render_text(report: dict, runs_dir: pathlib.Path) -> str:
    out = list(_DISCLAIMER)
    out.append("")
    out.append(f"runs_dir: {runs_dir}")
    out.append(f"n_rounds: {report['n_rounds']}   n_median_rounds: {report['n_median_rounds']} "
               f"(round {report['excluded_round']} excluded as warm-up)   "
               f"n_rows: {report['n_rows']}   n_median_rows: {report['n_median_rows']}")
    out.append("")

    out.append("| stage | median (ms) | min (ms) | max (ms) | n |")
    out.append("|---|---:|---:|---:|---:|")
    for name in _STAGES:
        stat = report["stages"].get(name)
        out.append(f"| {name} | {_fmt(stat['median']) if stat else '-'} | "
                   f"{_fmt(stat['min']) if stat else '-'} | {_fmt(stat['max']) if stat else '-'} | "
                   f"{stat['n'] if stat else 0} |")

    hint = report["dominant_stage"]
    out.append("")
    out.append(f"dominant_stage: {hint['stage'] or 'none'} "
               f"(median share {_fmt(hint['median_share'])} of {hint['share_of']}) - {hint['note']}")

    out.append("")
    if report["unmatched"]:
        out.append(f"unmatched generations ({len(report['unmatched'])}, reported never dropped):")
        for item in report["unmatched"]:
            out.append(f"  - arm={item['arm']} round={item['round']} gen={item['generation']} "
                       f"missing={','.join(item['missing'])}")
    else:
        out.append("unmatched generations: none")

    for arm, data in report["arms"].items():
        out.append("")
        out.append(f"## arm {arm}: n_rows={data['n_rows']} n_median_rows={data['n_median_rows']}")
        out.append("| stage | median (ms) | min (ms) | max (ms) | n |")
        out.append("|---|---:|---:|---:|---:|")
        for name in _STAGES:
            stat = data["stages"].get(name)
            out.append(f"| {name} | {_fmt(stat['median']) if stat else '-'} | "
                       f"{_fmt(stat['min']) if stat else '-'} | {_fmt(stat['max']) if stat else '-'} | "
                       f"{stat['n'] if stat else 0} |")
        arm_hint = data["dominant_stage"]
        out.append(f"dominant_stage: {arm_hint['stage'] or 'none'} "
                   f"(median share {_fmt(arm_hint['median_share'])} of {arm_hint['share_of']}) "
                   f"- {arm_hint['note']}")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, help="directory of paired <arm>_r<round>_{pane,backend}.txt logs")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of Markdown")
    parser.add_argument("--out", default=None, help="also write the rendered report to this file")
    args = parser.parse_args(argv)

    runs_dir = pathlib.Path(args.runs)
    report, errors = build_report(runs_dir)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2) if args.json else render_text(report, runs_dir)
    print(text)
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
