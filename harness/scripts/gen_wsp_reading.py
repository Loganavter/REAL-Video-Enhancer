"""Regenerate `harness/docs/wsp/READING.md` from the corpus.

The guide`s tables are derived (verdicts.yaml + the records/pages tree), the prose is a template in this
file. Run it after any verdict, record file or page lands; `harness/tests/test_wsp_reading.py` then
verifies the result against the files, so a stale guide fails the suite instead of rotting quietly.

    python3 harness/scripts/gen_wsp_reading.py            # from the repository root
    python3 harness/scripts/gen_wsp_reading.py --check    # exit 1 if the file on disk differs

The generated file opens with a header that is built here, not typed into the output: it carries the
regeneration command and a freshness hint taken from the corpus (the newest verdict date), never the
clock, because `--check` compares bytes and a "created at <now>" line would make every run differ.
"""
import argparse
import difflib
import glob
import os
import re
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# The corpus paths below are repo-relative and are read at import; chdir so `--check` works from any
# directory (a gate that only passes from one cwd is a gate nobody runs).
os.chdir(REPO)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from harness.paths import corpus_roots  # noqa: E402

ROOTS = corpus_roots()
VERDICTS = yaml.safe_load(open("harness/docs/wsp/verdicts.yaml"))
BY_ID = {v["id"]: v for v in VERDICTS}
recs = sorted(f for root in ROOTS for f in glob.glob(os.path.join(root["records"], "*.jsonl")))
pages = {os.path.basename(p)[:-4]: open(p, errors="replace").read()
         for root in ROOTS for p in sorted(glob.glob(os.path.join(root["pages"], "*.txt")))}
BASE = "harness/docs/wsp/verified"
REC_DIR = os.path.join(ROOTS[0]["records"])


def record_path(stem: str) -> str:
    """The record file for a stem, across every declared root (model files moved out of docs/wsp)."""
    for root in ROOTS:
        cand = os.path.join(root["records"], stem)
        if os.path.exists(cand):
            return cand
    return os.path.join(REC_DIR, stem)


def esc(s):
    return str(s or "").replace("|", r"\|").replace("\n", " ").strip()


def one_line(v):
    s = " ".join((v.get("statement") or "").split())
    sent = re.split(r"(?<=[.!?])\s+", s)[0]
    if len(sent) > 220:
        sent = sent[:217].rsplit(" ", 1)[0] + "..."
    return sent


def readers(stem):
    return sorted(p for p, t in pages.items() if f"{stem}.jsonl" in t)


def verdicts_for(stem):
    rd = readers(stem)
    out = set()
    for v in VERDICTS:
        ev = os.path.basename(str(v.get("evidence") or ""))
        if ev in rd or ev == f"{stem}.jsonl":
            out.add(v["id"])
    return sorted(out)


def nlines(f):
    return sum(1 for line in open(f) if line.strip())


def cell(items):
    return ", ".join(items) if items else "—"


def corpus_date() -> str:
    """The newest date in the registry - deterministic, and it moves when the data moves."""
    dates = [str(v.get("date") or "") for v in VERDICTS]
    return max((d for d in dates if d), default="none")


L = []
A = L.append

# The header is part of the generated text, so regeneration reproduces it byte for byte. No clock:
# `--check` compares bytes, and a timestamp would make the gate fail on the run after the one that
# wrote the file.
A("<!-- GENERATED FILE - do not edit by hand.")
A("     What: the guide to the evidence corpus. Its tables are derived from")
A("           harness/docs/wsp/verdicts.yaml and harness/docs/wsp/verified/ (records + pages);")
A("           the prose is a template in harness/scripts/gen_wsp_reading.py.")
A("     Regenerate, from the repository root: python3 harness/scripts/gen_wsp_reading.py")
A("     Verify:                              python3 harness/scripts/gen_wsp_reading.py --check")
A(f"     Data at generation: {len(VERDICTS)} verdicts, {len(recs)} record files, newest verdict date "
  f"{corpus_date()}.")
A("-->")
A("")
A("# Reading the evidence corpus (`harness/docs/wsp/`)")
A("")
A("This guide is an entry point, not a conclusion. It tells you where a number lives, how to tell whether it is "
  "still current, and how to answer \"did we measure or build X\" without reasoning from commit dates. "
  "Every count and id in the tables below is generated from the files and pinned by "
  "`harness/tests/test_wsp_reading.py`; re-run that test after editing this page.")
A("")
A("## 1. The four layers, and who owns truth")
A("")
A("| layer | file | what it holds | who checks it |")
A("|---|---|---|---|")
A("| 1 — the numbers | `verified/records/<lane>.jsonl`, one JSON `Record` per line | value, unit, population item-set, "
  "instrument, config, session, statistic, tier, provenance | `core.Record.validate()` on emit and on use; "
  "`Store.load()` refuses a duplicate id or a forged `items_sha` |")
A("| 2 — the page | `verified/<lane>.txt` | what was asked, the arms, the run command, the `@claim`/`@below` "
  "directives that cite record ids | `harness.cli check <page> --records <records> --bars ...` compares every "
  "directive field for field |")
A("| 3 — the conclusion | `verdicts.yaml` | `id`, `lane`, `status`, `scope`, `date`, `statement`, `evidence`, "
  "`superseded_by` | `harness.cli verdicts` refuses an unreadable registry (no scope, bad date, a chain that does "
  "not end at a current verdict) |")
A("| 4 — the view | `ledger.db`, `RESEARCH-LEDGER.md`'s generated `CURRENT STATE` block, `db export-md` | a queryable "
  "index and generated prose over layers 1–3 | `harness.cli db build` drops and rebuilds it from the files |")
A("")
A("**The DB is a cache; the files are truth.** Delete `ledger.db` and `db build` recreates it from a clone with no "
  "network. `RESEARCH-LEDGER.md` is 2,400 lines of history, cited by line number from old provenance tables, so it "
  "is never rewritten: only its marked `CURRENT STATE` block is generated. Everything below that block may be "
  "superseded. Follow `superseded_by` in the registry, never the position of a line in the ledger.")
A("")
A("Layer 2 is where people lose the thread: the page names its records in a `Records:` line and its run command, "
  "and ends with `@claim` lines. The prose can be skimmed; those directives are the load-bearing part. "
  "Records are grouper by lane name only — a record file and a page with the same stem are a convention, not a "
  "join; the join is the `@claim` id and the `Records:` line.")
A("")
A("## 2. How to read a `Record`")
A("")
A("A record is a tuple, not a scalar. The fields that do the work, and what each one refuses:")
A("")
A("| field | what it protects against | what a missing value licenses |")
A("|---|---|---|")
A("| `value` | a free-text number with no owner | nothing; a number in prose without a record id is not evidence |")
A("| `unit` | scale swaps (`s` vs `ms`, `pp` vs `%`): `UNITS` also fixes the *family* | nothing; a relation between "
  "different units is refused, even inside one family |")
A("| `population.kind` + `items` → `items_sha` + `n` | two equal labels over different frames/pairs; the label is "
  "for humans and is never compared | nothing; `Store.load()` refuses a stated hash that does not match the items, "
  "and a relation across different hashes is refused |")
A("| `instrument` | wall clock vs CUDA events, model reference vs engine render | nothing; a ratio between two "
  "instruments is refused |")
A("| `config` | a graph or precision edit quietly changing what the number describes | nothing; a comparison across "
  "configs must be re-measured |")
A("| `session` | machine drift between runs (larger than most effects here) | nothing; a cross-session ratio is "
  "downgraded to `assumed` by `Store.ratio` |")
A("| `statistic` | `worst_of` divided by `median`, or n=1 certified against a worst-of bar | nothing; `below()` "
  "requires the bar's statistic and `bar.min_n` |")
A("| `tier` = `measured` / `derived` / `assumed` | a cost model quoted as a measurement | `derived` must carry "
  "`formula` + `inputs` and is recomputed; `assumed` cannot carry a bar or a verdict |")
A("| `artifact` + `artifact_note` | a digest that points at a scratch directory someone cleaned | a `measured` "
  "record must name a run or an artifact; an artifact must be a repo-relative path with a matching digest, "
  "otherwise the record must say in `artifact_note` that it was not retained |")
A("")
A("Every directive on a page is a pointer into a record, not a second number. Example: `int8-window.txt` cites "
  "`R001`–`R005`; their tuples are in `records/int8-window.jsonl` (`R001` is a mean of 8 frames on the "
  "`bench_plan`-equivalent CUDA-event instrument). Read the tuple before the value.")
A("")
A("## 3. The reading procedure: \"is this number current?\"")
A("")
A("1. `PYTHONPATH=. python3 -m harness.cli verdicts` — refuse a broken registry before reading a single claim. Add "
  "`--cite <id> ...` to ask whether specific verdicts may be cited at all (a superseded one is REFUSED).")
A("2. `PYTHONPATH=. python3 -m harness.cli db build` — rebuild the cache from the files. Skip this only if you "
  "already did it in this checkout.")
A("3. `PYTHONPATH=. python3 -m harness.cli db current` — the lanes and their current verdicts; "
  "`PYTHONPATH=. python3 -m harness.cli db lane int8` — one lane's current verdicts and the records behind each "
  "`evidence` page.")
A("4. Find the lane in table A below, then follow `superseded_by` with "
  "`PYTHONPATH=. python3 -m harness.cli db lineage <verdict-id>` — the *current* verdict is the last one. "
  "A number quoted from an older id is stale by construction.")
A("5. Open that verdict's `evidence` page. Read the question, the arms and the run command; then read its "
  "`@claim` ids (and its `@below` bar ids) and look those ids up in the record file the page names. "
  "The page tells you what was compared; the record tells you on what population and with which instrument.")
A("6. Read the verdict's `scope` sentence last and quote it with the number. It is the configuration the "
  "conclusion is true of; without it, a result about a TRT builder travels to our Triton kernel and one about "
  "a 4 Mbps re-encode travels to BD material.")
A("7. If there is no verdict, stop calling the result a conclusion. The five verdict-less technique sets in "
  "table B and the worked example below are measurements whose prose has no `scope` and no lifetime. "
  "`db orphans` lists files no verdict's evidence page names; it cannot tell you whether a named file is "
  "load-bearing (see §5).")
A("")
A("Each step has a ceiling. The checker's own refusal list is printed by "
  "`PYTHONPATH=. python3 -m harness.cli scope` and is reproduced verbatim here:")
A("")
A("### What the check does not check (from `harness.cli scope`)")
A("")
A("```text")
A("NOT checked here (a green file is a floor, not a ceiling):")
A("  - whether a population LABEL is true (the item-set hash is checked, the human label is not)")
A("  - whether the item set is the one the DECISION needs")
A("  - whether a cost model is COMPLETE")
A("  - whether a cited pair DISCRIMINATES the mechanism (@cause checks that exactly one field")
A("    differs, not that the mechanism is the only candidate)")
A("  - free-text @derived lines: their arithmetic is not computable from text; only derived RECORDS")
A("    are recomputed (see --records)")
A("```")
A("")
A("The item-set hash proves *which* items were used, not that they were the right ones; "
  "`harness.cli source-check` is the partial mechanical answer for clip identity (§5).")
A("")
A("## 4. Lifetime and the ten retraction classes")
A("")
A("`status: current` is the only citable state. `superseded` and `refuted` both require a `superseded_by` that "
  "resolves to a current verdict; `verdicts` refuses a loop or a chain ending in a non-current verdict. "
  "A refuted claim is not merely old: its premise was checked and failed. The ten classes below are the ways "
  "this corpus produced retractions; each is named by verdict id, never by a line in the ledger.")
A("")
A("| failure class | verdict id | the corpus example (what the old reading missed) |")
A("|---|---|---|")
A("| population label | `gate-exceeds-bar-on-bd` | the same defect read 0.49% on a 4 Mbps re-encode labelled "
  "\"BD\" and reproduced on the real stream-copy cut; the label was false, not the measurement. `sources.yaml` "
  "and `source-check` now mark those two inputs `contaminated: true` |")
A("| instrument swap | `trt-int8-two-pass` | \"PReLU cannot join an int8 epilogue\" was true of TRT's builder; "
  "`int8-triton-block` measured the epilogue in our own Triton kernel. Same words, different object |")
A("| session drift | `int8-window` | a one-draw window number from `stage4` was replaced by a same-session "
  "window pair; the fp16 comparator itself moved across draws, so cross-session ratios are downgraded to `assumed` |")
A("| mean vs worst | `gate-exceeds-acceptance-bar` | a `mean_abs` gate statistic was read as if it were the "
  "worst-frame share the acceptance bar is defined on; the replacement verdict judges the worst frame |")
A("| calibration fork | `int8-body-built-before-calibration` | the certificate's reference called the upscaler, "
  "which built the body before the spread calibration frames existed; the body calibrated on one frame |")
A("| graph repartition | `b3-prelu-forms` | at C=32 PReLU fuses and the a*x+(1-a)*relu rewrite is slower; at C=64 "
  "the old conclusion held. Arithmetic unchanged, partition changed |")
A("| shared fault | `e17-prelu-rewrite` | two \"different\" PReLU forms agreed because they shared the same "
  "slope path; `gates.suspicious_identity` now flags five-digit agreement across instruments before it is "
  "reported as agreement |")
A("| false refusal | `int8-restart-under-gate` | `report8-no-temporal-reuse` refused the body as unreachable "
  "under the gate; with `tilesize=0` no `tile_upscaler` is created and the branch is reachable. The refusal "
  "was refuted, not merely superseded |")
A("| n=1 | `int8-certification-withdrawn` | the body's own first-frame certificate read a clean number on every "
  "run while the whole-clip picture was far worse; it is now a labelled gross sanity check, not an acceptance "
  "number |")
A("| artifact outside the repo | `streams-no-overlap` | record `R001` in `records/streams.jsonl` carries only a "
  "digest and states in `artifact_note` that no file in the tree matches it; the number survives, its material "
  "does not |")
A("")
A("## 5. The check commands: what each proves")
A("")
A("| command | proves | does not prove |")
A("|---|---|---|")
A("| `PYTHONPATH=. python3 -m harness.cli check <page> --records <jsonl> --bars harness/docs/claims-bars.json` | "
  "each `@claim`/`@below`/`@ratio`/`@bar` matches a record field for field; derived records recompute; a green "
  "that leaves an expected claim kind uncovered is refused | the five things in the quoted `NOT checked` list |")
A("| `PYTHONPATH=. python3 -m harness.cli verdicts` | the registry is readable: no duplicates, every scope/date/"
  "statement present, every supersession resolves to a current verdict | that a verdict's evidence page still "
  "exists, or that its population is the one the decision needs |")
A("| `PYTHONPATH=. python3 -m harness.cli db build` | the index was rebuilt from the files, idempotently | that "
  "the files are right; a cache can be true about stale files |")
A("| `PYTHONPATH=. python3 -m harness.cli db summary` | counts of records, claims, verdicts and statuses | "
  "whether any of them is load-bearing |")
A("| `PYTHONPATH=. python3 -m harness.cli db lane <text>` | current verdicts matching the text, with the records "
  "on their evidence pages | verdict-less record files — they have no row here |")
A("| `PYTHONPATH=. python3 -m harness.cli db lineage <id>` | the `superseded_by` chain, oldest replacement first | "
  "why the replacement was made; read the page for that |")
A("| `PYTHONPATH=. python3 -m harness.cli db orphans` | which *record files* no verdict's `evidence` page names ("
  "`paths.resolve` resolves the page, and the page names the file) | **nothing about ownership**: see below |")
A("| `PYTHONPATH=. python3 -m harness.cli db stale` | verdicts whose `evidence` path no longer exists | that the "
  "verdict is wrong; it only finds missing files |")
A("| `PYTHONPATH=. python3 -m harness.cli source-check harness/docs/wsp/sources.yaml --records \"harness/docs/wsp/verified/records/*.jsonl\"` | "
  "bit rate, packet count, colour tags and `-c copy` proof for named clips; lists records whose population names a "
  "`contaminated` input | whether the item set is the decision's population; short cuts need the packet proof |")
A("| `PYTHONPATH=. python3 -m harness.astcheck harness/*.py` | dead stores and use-before-assignment in the "
  "instruments | that an instrument measures the intended quantity |")
A("| `PYTHONPATH=. python3 -m harness.migrate \"harness/docs/claims-*.txt\"` | refuses a decision-bearing "
  "legacy finding that still lacks the tuple | that a record-backed finding is correct |")
A("| `PYTHONPATH=. python3 -m harness.cli scope` | prints the eight gate classes and the `NOT checked` list | "
  "any measurement; it is a declaration, not a run |")
A("")
A("**What `db orphans` means now.** A verdict's `evidence` names a `.txt`/`.md` page, and the page names the "
  "`.jsonl` files it reads. The view resolves each evidence locator through `harness.paths.resolve` (so old "
  "`docs/...` locators and plane `projects/...` locators still work), then lists the record files whose basename "
  "no cited page names. Basenames match as whole names: `int8-window.jsonl` is not covered by a mention of "
  "`int8-window-measured.jsonl`. At this base the view reports **109 of the 132 files under "
  "`verified/records/`**; a missing evidence page is warned about and cannot cover anything. It still says "
  "**nothing about ownership**: a named file may be unused, and an unnamed one may be load-bearing. "
  "Table B below is the ownership map you actually want.")
A("")
A("## 6. Lane map (generated from the files)")
A("")
A("### Table A — every verdict")
A("")
A("| id | status | lane | one line | evidence page | superseded_by |")
A("|---|---|---|---|---|---|")
for v in VERDICTS:
    A(f"| `{esc(v['id'])}` | {esc(v['status'])} | {esc(v.get('lane'))} | {esc(one_line(v))} | "
      f"`{esc(v.get('evidence') or '—')}` | {('`'+esc(v['superseded_by'])+'`') if v.get('superseded_by') else '—'} |")
A("")
A("### Table B — every record file")
A("")
A("A page \"reads\" a record file when the page text names that `.jsonl` file. A verdict \"rests on\" a file when "
  "its `evidence` is one of those pages (or the record file itself). `—` in the last column means **no verdict "
  "does** — the measurement exists, the conclusion does not.")
A("")
A("| file | records n | page that reads it | verdict resting on it |")
A("|---|---|---|---|")
for f in recs:
    stem = os.path.basename(f)[:-6]
    vs = verdicts_for(stem)
    A(f"| `records/{stem}.jsonl` | {nlines(f)} | {cell(['`'+p+'.txt`' for p in readers(stem)])} | "
      f"{cell(['`'+v+'`' for v in vs])} |")
A("")
A("The five technique sets that used to be measured with no conclusion - tail shuffle, head fusion, halo "
  "chain, epilogue fold and the g3 three-accumulator variant - were registered as verdicts on 2026-12-07 "
  "(`int8-tail-epilogue`, `int8-head-fusion`, `int8-hop-halo-chain`, `int8-epilogue-fold`, `int8-hop-g3`), "
  "each with its `scope` and the page as evidence. The channel-split experiment got one too (`int8-hop-csplit`, "
  "a negative result), so as of that date no record file is conclusion-less. A new page with records and no "
  "verdict shows up here as a `-` in the last column; the gate fails when that changes without this paragraph.")
A("")

# ---------------- production map ----------------
A("## 7. Production map (executable code, not comments)")
A("")
A("The corpus describes measurements; production is what the program executes. This table pins each technique "
  "to a **repo-relative `path:line` holding an executable statement** — an env default, a dispatch, a call site, "
  "a guard or a `raise`. A comment, a page or a verdict is never evidence in the last column. "
  "Statuses use exactly: `shipped-on`, `shipped-opt-in-default-off`, `lab-only`, `withdrawn`, `not-in-code`. "
  "Where int8 is marked opt-in, the reason is the CLI default `best` → fp16; `--quality_preset fast` or "
  "`--int8_fit int8` selects the body (`backend/src/render_video.py:100`).")
A("")
A("| technique / claim | verdict | page | records n | production status | code evidence |")
A("|---|---|---|---|---|---|")

ROWS = [
    # (name, verdict, page, records-file-or-None, status, path, line, token)
    ("int8-window", "int8-window-measured", "int8-window.txt", "int8-window.jsonl",
     "shipped-opt-in-default-off", "backend/rve-backend.py", 634,
     'default="best",'),
    ("int8-triton-block", "int8-triton-block", "int8-block.txt", "int8-block.jsonl",
     "shipped-opt-in-default-off", "backend/src/pytorch/compact/int8_body.py", 890,
     "hop_padded_kernel[grid](src_h,"),
    ("int8-tail-shuffle", "int8-tail-epilogue", "int8-tail-epilogue.txt", "int8-tail-shuffle.jsonl",
     "shipped-opt-in-default-off", "backend/src/pytorch/compact/int8_body.py", 967,
     "tail_int8_shuffle_kernel[grid]("),
    ("int8-head-fusion", "int8-head-fusion", "int8-head-fusion.txt", "int8-head-fusion.jsonl",
     "shipped-opt-in-default-off", "backend/src/pytorch/compact/int8_body.py", 188,
     "self.head_fused = ("),
    ("int8-hop-halo", "int8-hop-halo-chain", "int8-hop-halo-chain.txt", "int8-hop-halo.jsonl",
     "shipped-opt-in-default-off", "backend/src/pytorch/compact/int8_body.py", 170,
     'self.hop_halo = str(os.environ.get("RVE_HOP_HALO", "1"))'),
    ("int8-epilogue-fold", "int8-epilogue-fold", "int8-epilogue-fold.txt", "int8-epilogue-fold.jsonl",
     "lab-only", "backend/src/pytorch/compact/int8_body.py", 162,
     'self.fold = int(os.environ.get("RVE_INT8_EPILOGUE_FOLD", "0"))'),
    ("int8-hop-csplit", "int8-hop-csplit", "int8-hop-csplit.txt", "int8-hop-csplit.jsonl",
     "not-in-code", "backend/src/pytorch/compact/int8_body.py", 892,
     "BLOCK_M=self.block_m, C=self.cpad, READ_PADDED=rp,"),
    ("body_kernel_g3", "int8-hop-g3", "int8-window.txt", "int8-window.jsonl",
     "lab-only", "harness/model/esrgan-compact/scripts/int8_pipeline.py", 79, "def body_kernel_g3("),
    ("int8-graph-launcher", "int8-graph-launcher", "int8-block.txt", "int8-block.jsonl",
     "lab-only", "harness/model/esrgan-compact/scripts/int8_graph.py", 132, "g = torch.cuda.CUDAGraph()"),
    ("int8-certification-withdrawn", "int8-certification-withdrawn", "int8-probe-cost-2026-11-19.txt",
     "int8-probe-cost.jsonl", "withdrawn", "backend/src/render_video.py", 2414,
     "_certify = _forced not in"),
    ("int8-body-built-before-calibration", "int8-body-built-before-calibration", "int8-calibration-ordering.txt",
     "int8-calibration-ordering.jsonl", "shipped-opt-in-default-off",
     "backend/src/pytorch/upscale_torch.py", 728, 'if getattr(self, "int8Frames", None) is None:'),
    ("int8-split-calibration", "int8-split-calibration", "int8-calibration-ordering.txt",
     "int8-calibration-ordering.jsonl", "shipped-opt-in-default-off",
     "backend/src/pytorch/upscale_torch.py", 750, "body.calibrate(_frames)"),
    ("int8-asymmetric", "int8-asymmetric", "int8-block.txt", "int8-block.jsonl",
     "lab-only", "harness/model/esrgan-compact/scripts/int8_accuracy_sim.py", 136, "if asym:"),
    ("int8-tail-csc", None, "int8-tail-csc.txt", "int8-tail-csc.jsonl",
     "shipped-opt-in-default-off", "backend/src/pytorch/compact/int8_body.py", 219,
     'self.tail_yuv = bool(str(os.environ.get("RVE_TAIL_YUV", "1"))'),
    ("int8-grid-k-predict", None, "int8-grid-k-predict.txt", "int8-grid-k.jsonl",
     "shipped-opt-in-default-off", "backend/src/pytorch/compact/int8_body.py", 146,
     'self.grid_auto = str(_k_env or "").lower() in ("auto", "pick")'),
    ("int8-body-vs-model", "int8-body-vs-model", "int8-scales-bd.txt", "int8-scales-bd.jsonl",
     "lab-only", "harness/scripts/gate_sweep.py", 190,
     'ap.add_argument("--reference-kind", default="undeclared",'),
    ("reuse-ships-on-with-correction", "reuse-ships-on-with-correction", "reuse-decision-statistic.txt",
     "reuse-decision-statistic.jsonl", "shipped-on", "backend/rve-backend.py", 596, "default=True,"),
    ("reuse-correction-limit", "reuse-correction-limit", "reuse-mv-reference.txt", "reuse-mv-reference.jsonl",
     "shipped-on", "backend/src/render_video.py", 678,
     "self.temporalCorrection = ReferenceFrameCorrector()"),
    ("reuse-residual-imperceptible", "reuse-residual-imperceptible", "reuse-motion-content.txt",
     "reuse-motion-content.jsonl", "shipped-on", "backend/src/render_video.py", 657,
     "self.temporalReuseCorrection = bool(temporal_reuse_correction)"),
    ("gate-exceeds-bar-on-bd", "gate-exceeds-bar-on-bd", "gate-bd.txt", "gate-bd.jsonl",
     "shipped-on", "backend/src/render_video.py", 729,
     'noise_floor_refuse=(None if str(temporal_reuse_statistic) == "coarse" else 1.5),'),
    ("noise-floor-rises-on-bd", "noise-floor-rises-on-bd", "gate-bd.txt", "gate-bd.jsonl",
     "shipped-on", "backend/src/render_video.py", 967,
     'gate_max_chain=int(getattr(self, "temporalReuseMaxChain", 4)),'
),
    ("trt-int8-rate-79", "trt-int8-rate-79", "int8-tactics.txt", "int8-tactics.jsonl",
     "lab-only", "harness/model/esrgan-compact/scripts/probe_int8_tactics.py", 97, "stream = torch.cuda.Stream()"),
    ("streams-no-overlap", "streams-no-overlap", "streams.txt", "streams.jsonl",
     "lab-only", "harness/scripts/probe_strips.py", 185, "store.emit(Record("),
    ("pyramid-budget", "pyramid-budget", "pyramid-budget.txt", "pyramid-budget.jsonl",
     "lab-only", "harness/scripts/pyramid_budget.py", 168, "store.emit(Record("),
    ("cone-budget", "cone-budget", "cone-budget.txt", "cone-budget.jsonl",
     "lab-only", "harness/scripts/cone_budget.py", 140, "rid = store.emit(Record("),
    ("b3-prelu-forms", "b3-prelu-forms", "prelu-forms.txt", "prelu-forms.jsonl",
     "lab-only", "harness/scripts/probe_prelu_forms.py", 289, "store.emit(Record("),
]

def _resolve_line(lines: list[str], line: int, token: str) -> int:
    """The line the token is on: the declared one when it still holds, else the token's single occurrence.

    A hand-copied line number rots on every edit above it, and this map has now rotted twice in one session
    (RenderVideo.py:2185 -> 2194 -> 2230 for one token). The map is GENERATED, so it should be generated from the
    code: resolve the token when it is unambiguous, and keep the assertion loud when it is not - a token that
    disappeared or moved to two places is a citation nobody can check, not a number to guess.
    """
    if 1 <= line <= len(lines) and token in lines[line - 1]:
        return line
    hits = [i + 1 for i, text in enumerate(lines) if token in text]
    return hits[0] if len(hits) == 1 else line


for name, v, page, rf, status, path, line, token in ROWS:
    lines = open(path).read().splitlines()
    line = _resolve_line(lines, line, token)
    actual = lines[line - 1]
    assert token in actual, f"BAD CODE CITATION {path}:{line}\n token={token!r}\n line={actual!r}"
    assert not actual.strip().startswith("#"), f"comment line cited: {path}:{line}"
    n = nlines(record_path(rf)) if rf else "—"
    A(f"| `{name}` | {('`'+v+'`') if v else '—'} | `{page}` | {n} | {status} | "
      f"`{path}:{line}` :: {esc(token)} |")
A("")
A("`lab-only` means the code that produced the number lives in `harness/scripts/`, not in the render path; "
  "`not-in-code` means the executable statement in the last column shows the production path doing something "
  "else (the full-width CTA at `int8_body.py:789` has no channel split). `withdrawn` is a decision about a "
  "conclusion, not an absent module: the calibration half still ships.")
A("")
A("### LIVE-PROOF WANTED (supervisor, app interpreter)")
A("")
A("These cannot be settled from a static read; they are not claimed here:")
A("")
A("- `LIVE-PROOF WANTED:` `<app-python> -c \"from src.pytorch.UpscaleTorch import resolve_int8_fit; print(resolve_int8_fit(None,'best'), resolve_int8_fit(None,'fast'))\"` must print `fp16 int8`; that is the observation that makes the int8 rows `shipped-opt-in-default-off` rather than `shipped-on`.")
A("- `LIVE-PROOF WANTED:` render with the app interpreter, `--quality_preset fast`, and watch the RVE log for `int8 head FUSED`, `int8 tail FUSED with shuffle+residual` and `int8 hops: ZERO-HALO buffers in use`. All three must appear on a Compact model; if one is absent, that row's code branch was not taken even though the env default is 1.")
A("- `LIVE-PROOF WANTED:` the same log must carry `int8 calibration frames handed to the body` with a non-zero count and `int8 body first-frame sanity ... NOT an acceptance number`; the latter proves the sanity gate still runs as a gross check, not as the withdrawn probe certificate.")
A("")
A("### Reconciling corpus and production")
A("")
A("**Corpus says adopted, production does not do it (or only behind a default-off knob)**")
A("")
A("- `int8-window-measured`, `int8-triton-block`, `int8-tail-epilogue`, `int8-head-fusion`, `int8-hop-halo-chain`: the "
  "pages call the chain \"the shipped int8 default\", but `backend/rve-backend.py:634` sets `default=\"best\"` "
  "and `backend/src/render_video.py:100` resolves that to `fp16`. The body ships; it is opt-in.")
A("- `int8-epilogue-fold.txt` says `fold=1` is \"one environment variable away\"; on the default halo path "
  "`hop_padded_kernel` (`int8_kernels.py:34`) has no `FOLD` parameter, so `RVE_INT8_EPILOGUE_FOLD=1` does not "
  "reach a kernel call while `RVE_HOP_HALO` stays at its default 1.")
A("- `reuse-correction-limit`'s scope says \"the gate ships off by default\"; `backend/rve-backend.py:596` sets "
  "`--temporal_reuse` `default=True`, and `reuse-ships-on-with-correction` is the newer product verdict.")
A("")
A("**Production does it, no page/verdict records it**")
A("")
A("- `backend/src/pytorch/compact/int8_body.py:219-221` turns the tail's yuv420p payload on by default when the "
  "body runs (`int8-tail-csc.txt` has records but no verdict).")
A("- `backend/src/pytorch/compact/int8_body.py:146` implements an automatic grid-K pick behind `RVE_INT8_GRID_K=auto` "
  "(off by default); `int8-grid-k-predict.txt` has no verdict.")
A("- `backend/src/pytorch/upscale_torch.py:754` executes the first-frame sanity on every body build; no verdict "
  "covers the guard as a shipped behaviour (the verdict withdrawn is the probe certificate, not this call).")
A("")
A("**Page and code disagree on a number or a default**")
A("")
A("- `int8-epilogue-fold.txt:80` (\"one environment variable away\") vs "
  "`backend/src/pytorch/compact/int8_body.py:787` (default halo kernel has no `FOLD` argument).")
A("- `reuse-correction-limit` scope (\"ships off by default\") vs `backend/rve-backend.py:596` (`default=True`). "
  "The corpus itself contradicts its own newer verdict; the executable line wins.")
A("- `int8-hop-halo-chain.txt` reports a negative frame delta while an adjacent *comment* in "
  "`int8_body.py:165` still reads `+0.61 ms/frame net (+2.3%)`; the executable default at line 170 and the "
  "record file, not the comment, decide the shipped state. Comments are never code evidence here.")
A("")

A("## 8. Worked example: \"did we measure/build X for ESRGAN compact?\"")
A("")
A("For every X: verdict → page → records → app file. `none` on the verdict line means the conclusion was never "
  "registered, so there is no `scope` and no lifetime; it is a measurement, not a decision.")
A("")
A("### The int8 body as shipped")
A("")
A("- **Verdict:** `int8-triton-block` — page `int8-block.txt` → records `records/int8-block.jsonl`.")
A("- **Also current:** `int8-window-measured` (page `int8-window.txt`, `records/int8-window.jsonl`) for the whole "
  "window, `int8-body-hop` for the swept hop, `int8-body-vs-model` for the model-referenced picture. "
  "`trt-int8-two-pass` is superseded by `int8-triton-block`: it measured TRT's builder, not this kernel.")
A("- **Code:** `backend/src/pytorch/compact/int8_body.py` (`Int8Body.__call__`, `Int8Body._build`) and "
  "`backend/src/pytorch/compact/int8_kernels.py` (`body_prologue_kernel`, `hop_padded_kernel`). "
  "Enabled only when the render selects the fast path (§7).")
A("")
A("### The tail epilogue: shuffle + residual")
A("")
A("- **Verdict:** `int8-tail-epilogue` — page `int8-tail-epilogue.txt` → records `records/int8-tail-shuffle.jsonl`.")
A("- **Code:** `backend/src/pytorch/compact/int8_kernels.py::tail_int8_shuffle_kernel`, called from "
  "`backend/src/pytorch/compact/int8_body.py:864`; the env default `RVE_TAIL_SHUFFLE=1` is at line 203. "
  "The page's byte-identity claim is about the fold; with no verdict it has no `scope` field.")
A("")
A("### The head fusion")
A("")
A("- **Verdict:** `int8-head-fusion` — page `int8-head-fusion.txt` → records `records/int8-head-fusion.jsonl`.")
A("- **Code:** `backend/src/pytorch/compact/int8_kernels.py::head_int8_kernel`, selected by "
  "`RVE_HEAD_FUSED` (default 1) in `backend/src/pytorch/compact/int8_body.py:188` and called at line 701.")
A("")
A("### The halo chain")
A("")
A("- **Verdict:** `int8-hop-halo-chain` — page `int8-hop-halo-chain.txt` → records `records/int8-hop-halo.jsonl`.")
A("- **Code:** `backend/src/pytorch/compact/int8_body.py::_halo_buffers` (line 588), "
  "`RVE_HOP_HALO` default at line 170, `hop_padded_kernel` call at line 787 in "
  "`backend/src/pytorch/compact/int8_kernels.py`.")
A("")
A("### The g3 three-accumulator variant")
A("")
A("- **Verdict:** `int8-hop-g3` — page `int8-window.txt` → records `records/int8-window.jsonl`; registered "
  "2026-12-07 so the lab variant has a scope of its own instead of living inside another row's table.")
A("- **Code:** `harness/model/esrgan-compact/scripts/int8_pipeline.py::body_kernel_g3` (line 79), selected with `--kernel g3` / "
  "`--g3-layers`. There is no g3 kernel in `backend/src/pytorch/compact/`; it is a lab variant, not the shipped "
  "body.")
A("")
A("Read this the same way for any other X: find the id in table A, follow the page and its `@claim` ids into "
  "table B, then open §7 for whether the code actually runs it by default.")
A("")
A("## 9. What a new finding must look like")
A("")
A("1. A record file under `verified/records/` with the full tuple; a `measured` record names a run or an artifact, "
  "and an artifact is inside the repo with a matching digest (or `artifact_note` says it was not retained).")
A("2. A page under `verified/` stating the question, the arms and the exact run command, with `@claim`/`@below` "
  "directives that cite record ids and named bars; `harness.cli check <page> --records <file> --bars "
  "harness/docs/claims-bars.json` stays green.")
A("3. A verdict in `verdicts.yaml` with `status`, `scope`, `date`, `statement`, `evidence` pointing at that page; "
  "a superseding verdict also needs `superseded_by` resolving to a current one.")
A("4. If the finding is about production, an executable `path:line` in the §7 table and a status from the fixed "
  "vocabulary — never a comment, page or verdict as the code evidence.")
A("5. `PYTHONPATH=. python3 -m harness.cli verdicts` green, `python3 -m pytest harness/tests/test_wsp_reading.py -q "
  "-o addopts=\"\"` green after updating the generated tables, and every page citation by id, never by a ledger "
  "line number.")
A("")
A("The full rule is `harness/docs/wsp/README.md` — including the four-layer rule, the artifact rule and what the "
  "harness will never check. This guide teaches how to read that corpus; it does not replace it.")
A("")

TEXT = "\n".join(L)
OUT = "harness/docs/wsp/READING.md"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="compare the rendered page with the one on disk; exit 1 on drift")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    summary = (f"{len(L)} lines; {len(VERDICTS)} verdicts; {len(recs)} record files; "
               f"{len(ROWS)} production rows")
    if args.check:
        current = open(args.out, errors="replace").read() if os.path.exists(args.out) else ""
        if current == TEXT:
            print(f"{args.out}: up to date ({summary})")
            return 0
        diff = difflib.unified_diff(current.splitlines(), TEXT.splitlines(),
                                    fromfile=f"{args.out} (on disk)",
                                    tofile=f"{args.out} (generated)", lineterm="", n=3)
        print("\n".join(list(diff)[:80]), file=sys.stderr)
        print(f"{args.out}: STALE - re-run python3 harness/scripts/gen_wsp_reading.py", file=sys.stderr)
        return 1
    open(args.out, "w").write(TEXT)
    print(f"wrote {args.out} {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
