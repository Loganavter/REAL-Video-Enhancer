#!/usr/bin/env python3
"""Offline per-stage profiler for the 60-step preview-splitter gesture.

This tool READS TEXT LOGS ONLY. It does not boot the app, take the GPU lock, drag the splitter, or
produce a new measurement. Every number it prints is an aggregate of stage timings somebody else
already recorded, and the header says so on purpose: a reader must not mistake this table for a fresh
run. `dominant_stage` is a HINT from arithmetic on those aggregates - not a claim about the app, not a
verdict, and not a substitute for the supervisor's decision from a real, locked, same-session gesture.

Why it exists (owner, 2026-12-01: "странно что так долго"): after pinning the preview's QRhi color
buffer a real 60-step drag still costs ~1.3 s (median 1363 -> 1344 ms, ~22 ms/step). One texture
rebuild is ~0.3 ms, so the render target is not the cause. This instrument produces the stage table
that has to exist BEFORE a fix is proposed.

Input convention -- pinned here so a live run and a fixture name files the same way. The app does not
yet write splitter stage lines, so this instrument DEFINES an explicit format (no app source is
modified in this cell; the supervisor adds the instrumentation at the call sites listed in DONE.md):

    splitter: round=<R> step=<N> stage=<name> ms=<float> [arm=<label>]

* `R` is a positive integer (round 1 is warm-up and excluded from all statistics);
* `N` is a non-negative integer (the step index within a round, 0..59 for the 60-step gesture);
* `<name>` is one of the stage names below; `ms` is a non-negative duration;
* `arm` is optional (A/A or A/B label; defaults to `default`).

Blank lines, `#` comments, and lines that do not start with `splitter:` are ignored, so a whole app
log can be handed in and only the splitter records are read. A line that DOES start with `splitter:`
but is malformed, carries an unknown stage, or duplicates a (round, step, stage) is an error.

Stages (the five named in the task plus the geometry stage from the Mandate):

    event_delivery       splitterMoved delivery into the slot
    splitter_geometry    QSplitter's own resize of its panes
    column_width_write   RETIRED 2026-12-02 (the strip width statement; still parsed so old logs read the same)
    ribbon_reflow        general_settings._reflow_ribbon, driven by the card's Resize
    repaint              QWidget repaint / composite
    settings_write       _flush_split's debounced settings write
    step_total           the per-step wall clock; the DENOMINATOR of the dominant hint

A step must log `step_total` and at least one part stage. A step missing its total (or carrying a
total but no part stage) is "unmatched": it is an error naming round/step, never a row with a silently
missing denominator. An empty corpus, a missing file, a malformed line, or a corpus whose only steps
are in round 1 is a hard error (exit 2) - never a pretty empty table.

The aggregation helpers (`_stats`, `_fmt`) are imported from `seek_e1_report`, not duplicated; this
tool applies them to splitter rows and keeps the same round-1-exclusion caution.

Usage:
    python3 harness/scripts/splitter_profile.py --log FILE [--json] [--out FILE]
Exit: 0 with a report, 2 with the exact offending names/lines on stderr (fail closed).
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
# importable as `harness.scripts.splitter_profile`. Never re-implement the aggregation helpers here.
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_os.path.dirname(_HERE))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import seek_e1_report  # noqa: E402  (the shared _stats/_fmt aggregation helpers)

#: The shared aggregation/format helpers, imported rather than re-implemented.
_stats = seek_e1_report._stats
_fmt = seek_e1_report._fmt

#: The part stages that compete for `dominant_stage`; `_TOTAL_STAGE` is their denominator only.
_PART_STAGES = ("event_delivery", "splitter_geometry", "column_width_write",
                "ribbon_reflow", "repaint", "settings_write")
_TOTAL_STAGE = "step_total"
_STAGES = _PART_STAGES + (_TOTAL_STAGE,)
_DEFAULT_ARM = "default"
_HINT_LABEL = "HINT ONLY - arithmetic on log aggregates; NOT a claim about the app"

_DISCLAIMER = (
    "# Splitter drag stage profile - LOG AGGREGATES, NOT A NEW MEASUREMENT",
    "# Source: a text gesture log of `splitter: round=... step=... stage=... ms=...` lines (this tool reads text only).",
    "# Medians / min / max are over rounds >= 2 only; round 1 is warm-up and excluded from statistics.",
    "# dominant_stage is a hint from log arithmetic, not a claim about the app.",
)

#: `splitter: round=2 step=17 stage=repaint ms=3.42 arm=base`; arm is optional.
_LINE = re.compile(
    r"^splitter:\s+round=(?P<round>[1-9]\d*)\s+step=(?P<step>\d+)\s+"
    r"stage=(?P<stage>[a-z_]+)\s+ms=(?P<ms>\d+(?:\.\d+)?)\s*"
    r"(?:arm=(?P<arm>[A-Za-z0-9_.-]+))?\s*$"
)


def parse(lines, source: str = "<log>") -> tuple[dict, list[str]]:
    """Parse splitter stage lines into `{(arm, round, step): {stage: ms}}` and exact errors.

    Other app log lines are ignored; a `splitter:` line that is malformed, names an unknown stage,
    or repeats a stage for the same step is an error that names `source:lineno`.
    """
    steps: dict[tuple[str, int, int], dict[str, float]] = {}
    errors: list[str] = []
    n_splitter_lines = 0
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#") or not line.startswith("splitter:"):
            continue
        n_splitter_lines += 1
        match = _LINE.match(line)
        if not match:
            errors.append(f"splitter_profile: malformed line {source}:{lineno}: {line!r}")
            continue
        stage = match.group("stage")
        if stage not in _STAGES:
            errors.append(f"splitter_profile: unknown stage {stage!r} at {source}:{lineno}")
            continue
        key = (match.group("arm") or _DEFAULT_ARM, int(match.group("round")), int(match.group("step")))
        bucket = steps.setdefault(key, {})
        if stage in bucket:
            errors.append(f"splitter_profile: duplicate stage {stage!r} for {key} at {source}:{lineno}")
            continue
        bucket[stage] = float(match.group("ms"))
    if not n_splitter_lines:
        errors.append(
            f"splitter_profile: no splitter stage lines in {source} - empty corpus "
            "(need `splitter: round=... step=... stage=... ms=...` lines)")
    return steps, errors


def _unmatched(steps: dict) -> list[dict]:
    """Steps that cannot take part in the dominant arithmetic: no total, or no part stage."""
    out: list[dict] = []
    for key, row in sorted(steps.items()):
        missing: list[str] = []
        if _TOTAL_STAGE not in row:
            missing.append(_TOTAL_STAGE)
        if not any(name in row for name in _PART_STAGES):
            missing.append("part_stages")
        if missing:
            out.append({"arm": key[0], "round": key[1], "step": key[2], "missing": missing})
    return out


def _dominant_hint(rows: list[dict], stats: dict) -> dict:
    """Part stage with the largest median share of `step_total` (adapted from seek_e1_report)."""
    denominator = _TOTAL_STAGE
    denom_stats = stats.get(denominator)
    if not denom_stats or denom_stats["median"] <= 0:
        return {"stage": None, "median_share": None, "share_of": denominator, "note": _HINT_LABEL}

    candidates: list[tuple[float, str]] = []
    for name in _PART_STAGES:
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


def aggregate(steps: dict) -> dict:
    """Aggregate all steps; statistics use rounds >= 2, other counts include every round."""
    rows: list[dict] = [dict(row, arm=key[0], round=key[1], step=key[2]) for key, row in steps.items()]
    median_rows = [row for row in rows if row["round"] >= 2]
    stages = {name: _stats([row[name] for row in median_rows if row.get(name) is not None])
              for name in _STAGES}

    per_arm: dict[str, dict] = {}
    for arm in sorted({row["arm"] for row in rows}):
        arm_rows = [row for row in median_rows if row["arm"] == arm]
        arm_stages = {name: _stats([row[name] for row in arm_rows if row.get(name) is not None])
                      for name in _STAGES}
        per_arm[arm] = {
            "n_steps": len([row for row in rows if row["arm"] == arm]),
            "n_median_steps": len(arm_rows),
            "stages": arm_stages,
            "dominant_stage": _dominant_hint(arm_rows, arm_stages),
        }

    return {
        "kind": "splitter-log-aggregates-not-a-measurement",
        "n_rounds": len({row["round"] for row in rows}),
        "n_median_rounds": len({row["round"] for row in median_rows}),
        "excluded_round": 1,
        "n_steps": len(rows),
        "n_median_steps": len(median_rows),
        "stages": stages,
        "dominant_stage": _dominant_hint(median_rows, stages),
        "arms": per_arm,
    }


def build_report(log_path) -> tuple[dict | None, list[str]]:
    """Parse, validate and aggregate. On any fail-closed error the report is None."""
    path = pathlib.Path(log_path)
    if not path.is_file():
        return None, [f"splitter_profile: no log file at {path}"]
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    steps, errors = parse(lines, source=str(path))
    if errors:
        return None, errors
    unmatched = _unmatched(steps)
    if unmatched:
        return None, [
            f"splitter_profile: unmatched step arm={item['arm']} round={item['round']} "
            f"step={item['step']} missing={','.join(item['missing'])} in {path}"
            for item in unmatched
        ]
    if not steps:
        return None, [f"splitter_profile: no splitter steps in {path} - empty corpus"]
    report = aggregate(steps)
    if not report["stages"][_TOTAL_STAGE]:
        return None, [
            f"splitter_profile: no statistics from {path} - every step is in round 1 (warm-up, excluded); "
            "a corpus needs at least one round >= 2"]
    return report, []


def _stage_table(out: list[str], stages: dict) -> None:
    out.append("| stage | median (ms) | min (ms) | max (ms) | n |")
    out.append("|---|---:|---:|---:|---:|")
    for name in _STAGES:
        stat = stages.get(name)
        out.append(f"| {name} | {_fmt(stat['median']) if stat else '-'} | "
                   f"{_fmt(stat['min']) if stat else '-'} | {_fmt(stat['max']) if stat else '-'} | "
                   f"{stat['n'] if stat else 0} |")


def render_text(report: dict, log_path) -> str:
    out = list(_DISCLAIMER)
    out.append("")
    out.append(f"log: {log_path}")
    out.append(f"n_rounds: {report['n_rounds']}   n_median_rounds: {report['n_median_rounds']} "
               f"(round {report['excluded_round']} excluded as warm-up)   "
               f"n_steps: {report['n_steps']}   n_median_steps: {report['n_median_steps']}")
    out.append("")
    _stage_table(out, report["stages"])

    hint = report["dominant_stage"]
    out.append("")
    out.append(f"dominant_stage: {hint['stage'] or 'none'} "
               f"(median share {_fmt(hint['median_share'])} of {hint['share_of']}) - {hint['note']}")

    for arm, data in report["arms"].items():
        out.append("")
        out.append(f"## arm {arm}: n_steps={data['n_steps']} n_median_steps={data['n_median_steps']}")
        _stage_table(out, data["stages"])
        arm_hint = data["dominant_stage"]
        out.append(f"dominant_stage: {arm_hint['stage'] or 'none'} "
                   f"(median share {_fmt(arm_hint['median_share'])} of {arm_hint['share_of']}) "
                   f"- {arm_hint['note']}")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="text log of splitter stage lines")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of Markdown")
    parser.add_argument("--out", default=None, help="also write the rendered report to this file")
    args = parser.parse_args(argv)

    report, errors = build_report(args.log)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2) if args.json else render_text(report, args.log)
    print(text)
    if args.out:
        pathlib.Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
