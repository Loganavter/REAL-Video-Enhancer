# Recorded preview sessions (frozen 2026-12-12)

Sanitised copies of four real `preview-log.txt` sessions, plus the app-log lines
that belong to the last one. These are evidence, not invented examples: the
parser in `tests/preview/replay/records.py` reads them and the `*.json` files pin
what it read on the day the audit was taken.

## Selection rule

Split the raw file on `# preview telemetry session`, keep every session whose
text contains `row=cancelled`, take the **last four** in file order. That yields:

| stamp | header time | pid | presses | decides | arrivals | source lines |
|---|---|---|---:|---:|---:|---|
| `2026-12-12T15-06-32` | 15:06:32 | 3841331 | 4 | 4 | 9 | 66846–69319 |
| `2026-12-12T15-08-53` | 15:08:53 | 3850919 | 0 | 0 | 2 | 69320–70141 |
| `2026-12-12T15-09-34` | 15:09:34 | 3853150 | 0 | 0 | 2 | 70142–70964 |
| `2026-12-12T15-10-14` | 15:10:14 | 3856163 | 6 | 6 | 5 | 70965–73992 |

The last session carries the case study: `seek press target_s=160.255`,
`seek decide press=6 route=unprocessed answerable=1`, `frame cleared gen=5`,
an engine `Cleared`, an engine `SourcePreview`, and a compare ask that answers
`none`. Its app-log lines are in `app-3856163.log`, joined to the session by the
process id in the display line (the app log has no session header).

## File contract

* `<stamp>.log` — one session, sanitised, unmodified apart from path replacement.
  Line numbers in the JSON are 1-based within this file; the header is line 1.
* `<stamp>.json` — `header`, `pid`, the source line span, the record census
  (`counts`), and `expected`: one row per press with its logged `route`,
  `answerable` and `target_s`, one row per clear with whether a line named a
  cause and whether a picture arrived before the next clear, and the arrival
  line numbers. `verdicts_frozen` says when these claims were captured.
* `app-3856163.log` — the app-log `preview unprocessed ->` lines (and the
  display line carrying the pid) for the final session. Sanitised the same way.

## Sanitisation

`tests/preview/replay/sanitise.py` replaces, many-to-one and in this order:

1. temporary-directory paths -> `/media/out.mkv`;
2. absolute home paths and `~` user paths -> `/media/clip.mov`.

The replacement is stable across runs, so a fixture diff means the record
changed. A test asserts that no fixture contains a user-home or temporary
path string; the raw logs stay outside git and are never copied verbatim.
