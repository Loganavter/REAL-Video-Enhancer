"""Records for the hop's index-arithmetic test: three arms, one spatial decomposition, identical codes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness.core import Population, Record, Store  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="harness/model/esrgan-compact/logs/hop-index/probe.json")
    ap.add_argument("--out", default="harness/docs/wsp/verified/records/int8-hop-index.jsonl")
    ap.add_argument("--session", required=True)
    ap.add_argument("--clip", default="bd_violet20s")
    a = ap.parse_args(argv)

    with open(a.probe, "rb") as fh:
        raw = fh.read()
    pr = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    pop = Population.of("frames", (f"{a.clip}#frame{pr['frame']}",),
                        f"{a.clip} frame {pr['frame']}, one hop of the int8 body, addressing arms over "
                        f"the same zero-haloed buffers")
    inst = (f"torch.cuda.Event around {pr['iters']} launches behind 3 warm-ups, {pr['rounds']} "
            f"interleaved rounds, medians of rounds 2+")
    cfg = (f"int8 hop 64->64 3x3, BLOCK_M 128, 4 warps, 16200 CTAs, READ_PADDED/WRITE_PADDED=1; arms differ "
           f"only in how the address is computed; tile-2d BW={pr['bw']}; codes identical to the shipped arm "
           f"({pr['codes_vs_shipped']})")
    st = Store(session=a.session)
    ids = {}
    labels = {
        "shipped": "hop_padded_kernel as shipped (W a runtime value, rows // W and rows % W per block)",
        "const-W": "the same body with W a tl.constexpr (the divisions become compile-time)",
        "tile-2d": "one CTA per (row, width block): h is a scalar, no division at all",
    }
    for i, (arm, label) in enumerate(labels.items(), start=1):
        rid = f"I{i:03d}"
        ids[arm] = rid
        st.emit(Record(value=round(pr["median_ms"][arm], 4), unit="ms",
                       population=Population(kind=pop.kind, items=pop.items,
                                             label=f"{pop.label}, arm {arm}: {label}"),
                       instrument=inst, config=cfg, session=a.session, statistic="median",
                       tier="measured", id=rid, run="harness/model/esrgan-compact/scripts/hop_index_probe.py",
                       artifact=a.probe, extra={"artifact_sha256": digest, "arm": arm}))
    # The ratio is recomputed from the ROUNDED medians that were recorded, not from the raw ones: the
    # harness rebuilds a ratio from its inputs and refuses a value that disagrees by the rounding.
    rounded = {arm: round(pr["median_ms"][arm], 4) for arm in labels}
    for j, arm in enumerate(("const-W", "tile-2d"), start=1):
        st.emit(Record(value=round(rounded["shipped"] / rounded[arm], 6), unit="x",
                       population=Population(kind=pop.kind, items=pop.items,
                                             label=f"{pop.label}, speedup of {arm} over the shipped arm"),
                       instrument=inst, config=cfg, session=a.session, statistic="median",
                       tier="derived", id=f"I9{j:02d}", formula=f"{ids['shipped']}/{ids[arm]}",
                       inputs=[ids["shipped"], ids[arm]], run="harness/model/esrgan-compact/scripts/hop_index_probe.py"))
    st.dump(a.out)
    print(st.claims_text().strip())
    print(f"# -> {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
