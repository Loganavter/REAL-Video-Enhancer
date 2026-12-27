# Benchmarking RVE

Performance numbers are evidence, not opinions. A number is a record:
`(value, unit, population, instrument, config, session, n, statistic)`. If any
of those is missing, the number is a smoke test and must not be compared with
another run.

This page is the contract for performance work in RVE: TensorRT stack updates,
engine-build changes, graph rewrites, render-loop changes and model/kernel
experiments.

## Non-negotiable rules

1. **One GPU job at a time.** Wrap every benchmark in the host GPU lock:
   ```bash
   flock -n /var/tmp/opencode/gpu.lock <command>
   ```
   A second render or engine build on the card invalidates both numbers.
   `nvidia-smi` utilisation is not an idle check.
2. **One session, interleaved.** Build both engines first, then time both arms
   inside the same process/session, alternating order across at least 3 rounds.
   Use the median of round medians. Run-to-run drift is roughly ±15% inside a
   session and up to ~26% across sessions; a cross-session comparison is not a
   measurement.
3. **A/A before A/B.** Render the unchanged configuration twice and require
   byte identity before trusting a refusal or a speedup. The pipeline is
   deterministic; an A/A mismatch means the instrument or the environment is
   broken.
4. **State the population.** GPU, driver, CUDA, torch, torch-tensorrt/RTX,
   TensorRT/TRT-RTX, model, input dimensions, precision, optimisation level,
   tiling level, build cache state, sample count and statistic. "ms/frame" is
   not a measurement until all of these are named.
5. **n = 1 is a smoke test.** One frame or one run can only prove that a path
   executes. It cannot support a comparison or a claim.
6. **Picture parity is part of the timing.** For a TensorRT graph or precision
   change, compare the output against the reference on a spread sample: the
   decision statistic is the share of pixels more than **8 levels** off in any
   channel on the **worst frame**, bar **0.1%**. PSNR/VMAF are second opinions,
   never the criterion.
7. **Record what was not checked.** Every report ends with its uncovered scope
   (4K, another model, another card, NVENC, the full render loop, Windows, …).
   A green table is a floor, not proof of the product path.
8. **Do not generalise across cards, clips or models.** A result on an RTX
   4060 Ti at 854×480 with one Compact model says nothing about a 4090, 4K,
   RIFE or another architecture without a fresh measurement.

## The auto-selection map (what must stay measured)

RVE ships a baked map that chooses TensorRT-RTX ("fast") versus standard
TensorRT ("best") per architecture, parameter bucket, shape and clip length.
The sources of truth are:

- `backend/rve_backend/pytorch/preflight.py::_PROFILES` — per-architecture anchors
  `(params, standard_build_s, standard_ms, rtx_build_s, rtx_ms)` at 854×480;
  `resolve_preflight` compares `build + frames × ms/frame`, prefers a cached
  engine first, honours `RVE_TRT_FLAVOR`, and falls back to RTX/fast for any
  unmeasured architecture or missing standard anchor.
- `backend/rve_backend/pytorch/preflight.py::_GENERATION_PROFILES` — optional
  generation-keyed overrides (`turing`, `ampere`, `ada`, `blackwell`, …). The
  caller passes the GPU generation derived from compute capability; if that
  generation has an entry for the architecture it is used, otherwise the base
  `_PROFILES` table is the fallback. A missing generation or a missing model in
  that generation never fails — it simply takes the best available table.
- `backend/rve_backend/pytorch/trt_level_adapter.py` — level-5 builder anchors
  (`_BUILD5_ANCHORS`, `LEVEL5_ARCHITECTURES`) and the 300 s default build
  budget used by `--trt_optimization_level auto`.
- `backend/rve_backend/pytorch/trt_runtime_select.py` + `gpu_profile.py` — local
  `gpu-profile.json` measurements that override the baked anchors for a
  matching hardware fingerprint/model/configuration; cache hits and explicit
  pins take precedence over both.

Current baked map snapshot (2026-12-21 same-session rerun; verify against the
code before editing — the map is the source of truth). Configuration: RTX 4060
Ti, 854×480, tiling-full, torch_tensorrt 2.15.0, standard TensorRT 11.4.0.106
vs TensorRT-RTX 1.7.1.116; opt-5 for RealESRGAN Compact, opt-3 for the other
rows; fp16 for
Compact/ESRGAN/SCUNet/OmniSR/SPAN/Real Time MoSR/SPANPlus, fp32 for
DRUNet/SwinIR-M/SwinIR-S/DAT/PLKSR/DnCNN; PReLU→relu+slope·min(x,0) rewrite on
RTX Compact (17 modules); headpad 5 for
Compact/ESRGAN/SwinIR-S/SwinIR-M/DAT/DnCNN, 0 for
DRUNet/SCUNet/OmniSR/Real Time MoSR (RepConv head skip)/SPANPlus (Conv3XC
head skip); 3 interleaved subprocess rounds, 10 warmup + 40 timed (median of
round medians) unless noted; parity and A/A on 16 spread `clip_a` frames for
paired rows, RTX-only 2-frame A/A smoke for unpaired rows:

| Architecture | Params | Standard build s | Standard ms | RTX build s | RTX ms |
|---|---:|---:|---:|---:|---:|
| RealESRGAN Compact | 603,532 | 30.295 | 9.125 | 1.125 | 10.426 |
| ESRGAN | 16,700,867 | 69.258 | 601.835 | 9.595 | 684.915 |
| OmniSR | 805,376 | — | — | 9.070 | 328.932 |
| SCUNet | 17,946,072 | 489.049 | 135.215 | 15.764 | 132.622 |
| DRUNet | 32,640,960 | 25.762 | 105.573 | 1.477 | 106.250 |
| SPAN (2x_AniSD_G6i1_SPAN_215K, 48nf) | 2,221,140 | 40.859 | 12.931 | 1.216 | 13.470 |
| PLKSR (1xDeH264_realplksr) | 7,366,595 | 38.585 | 595.623 | 3.907 | 650.228 |
| DnCNN (dncnn_color_blind.pth) | 671,107 | 5.585 | 35.498 | 0.789 | 36.223 |
| Real Time MoSR (1xDeH264_RTMoSR.pth) | 2,820,738 | 35.262 | 17.300 | 1.312 | 6.957 |
| SPANPlus (2x_ModernSpanimationV3.pth) | 2,219,195 | 8.873 | 41.149 | 1.618 | 21.281 |
| SwinIR-M | 11,723,659 | — | — | 20.148 | 2865.339 |
| SwinIR-S | 932,328 | — | — | 13.199 | 631.486 |
| DAT | 11,220,231 | — | — | 39.820 | 5723.798 |

For the paired rows the standard/RTX per-frame millisecond ratio is: Compact
0.875, ESRGAN 0.879, DRUNet 0.994, SPAN 0.960, PLKSR 0.916, SCUNet 1.020,
DnCNN 0.980, Real Time MoSR 2.487, SPANPlus 1.934. RTX is much faster to build
on every row; the per-frame winner differs per row (standard slightly ahead for
Compact, ESRGAN, DRUNet, SPAN, PLKSR and DnCNN; RTX ahead for SCUNet, Real Time
MoSR and SPANPlus) and `auto` picks by total build + frames × ms.

Record ids are file-qualified because the two same-day record files reuse
R-numbers independently — always cite the file plus the R-id:

- `table-2026-12-21.jsonl` (harness `check` PASS): Compact builds R001/R003,
  ms R005/R006, parity R008/R009, A/A R010; SCUNet builds R011/R013, ms
  R015/R016, parity R018/R019, A/A R020; OmniSR standard build R021, ms R023;
  SwinIR-M standard build R024, ms R026; SwinIR-S standard build R027, ms R029;
  DAT standard build R030, ms R032 (the earlier R033/R035 citation was stale);
  DnCNN builds R033/R035, ms R037/R038, parity R040/R041, A/A R042; Real Time
  MoSR builds R043/R045, ms R047/R048, parity R050/R051, A/A R052; SPANPlus
  builds R053/R055, ms R057/R058, parity R060/R061, A/A R062.
- `trt-rtx-arch-ab.jsonl` (same-day earlier records): SPAN builds R001/R003,
  ms R005/R006, parity R008/R009, A/A R010; PLKSR builds R011/R013, ms
  R015/R016, parity R018/R019, A/A R020; ESRGAN builds R021/R023, ms
  R025/R026; DRUNet builds R031/R033, ms R035/R036.

Honest coverage notes for this rerun:

- OmniSR, SwinIR-M, SwinIR-S and DAT standard builds were deliberately skipped
  per owner (the heavy standard path was not waited on); their standard
  anchors are `None` (the old cross-session anchors were removed), `auto` falls
  back to RTX/fast for any clip length, and an explicit `best` still resolves
  best. Those RTX-only rows have only a 2-frame RTX A/A smoke, not a
  cross-stack parity claim.
- SCUNet standard took 489.049 s and is included.
- SPAN and PLKSR are paired rows with full standard/RTX parity (0.000% of
  pixels more than 8 levels off, peak 2) and byte-identical A/A.
- DnCNN, Real Time MoSR and SPANPlus are paired rows too: 0.000% of pixels more
  than 8 levels off with peak 1 and bit-identical A/A on the same 16 spread
  `clip_a` frames. DnCNN is fp32 (headpad 5); Real Time MoSR and SPANPlus are
  fp16 with the head skipped (headpad 0).
- NAFNet (`nafnet_gopro1x.pth`, 17113347 params) was measured but NOT baked:
  standard-vs-RTX parity failed (worst 22.285% of pixels more than 8 levels
  off, peak 148/255, 4/16 854x480 frames over the 0.1% bar; PyTorch fp32 also
  disagrees with both arms on those frames). Tracked as
  `rve-trt-rtx-nafnet-parity-2026-12-21`. An unmeasured architecture still
  resolves to the conservative RTX/fast fallback; there is no NAFNet `_PROFILES`
  row.
- The baked SPAN anchor is the 48nf AniSD representative
  (`2x_AniSD_G6i1_SPAN_215K`) only. Other SPAN variants were measured in the
  same session and differ: Modern2 (same parameter count) standard 13.196 ms
  vs RTX 12.916 ms, builds 3.607 s / 1.197 s; DeH264 52nf standard 18.298 ms
  vs RTX 18.444 ms, builds 32.745 s / 1.195 s; Nomos8k standard 13.783 ms vs
  RTX 13.293 ms, builds 5.181 s / 1.255 s. These are documented in
  investigation §1b and are deliberately **not** extra `_PROFILES` rows, to
  avoid same-parameter anchor collisions in the `params`-based lookup.
- SwinIR-M, SwinIR-S and DAT used reduced timing iterations (10+3, 20+5, 5+2
  timed+warmup per round); all other rows used 40+10.

The level-5 paragraph below (`_BUILD5_ANCHORS`) is a separate older
trt-opt-levels dataset and was **not** re-measured by this preflight anchor
rerun; it is not a claim from this table.

The level-5 map currently covers ESRGAN (16.7M and 5.0M parameter buckets) and
RealESRGAN Compact (603k and 46k buckets) across shape buckets; SPAN, DRUNet,
DnCNN, PLKSR, OmniSR and RIFE 4.6 measured ~0% gain (SCUNet was slower at
level 5), and DAT/SwinIR did not build through the shipped path. NAFNet,
RTMoSR and the other RIFE classes have no anchors and therefore resolve to the
conservative RTX/fast + level-3 fallback.

Every benchmark gate for a stack/model change must cover **all entries in the
baked map**, not only Compact: at minimum all `_PROFILES` anchors above plus
the `_BUILD5_ANCHORS` families and one currently unmeasured/fallback family
(RIFE or NAFNet/RTMoSR) to prove the fallback path. If a standard build is too
expensive to run in the gate, record the skip explicitly in the map/report
rather than silently keeping a stale anchor.

## GPU generations (contribution slots)

TensorRT tactics and kernel selection are architecture-specific: Turing,
Ampere, Ada and Blackwell can pick different tactics for the same graph, and a
layer/fusion census from one generation is not a prediction for another. The
baked `_PROFILES` / `_BUILD5_ANCHORS` values above were measured on an
**RTX 4060 Ti (Ada, compute capability 8.9)** and must not be treated as
universal.

This table is the contribution layout for per-generation measurements. A row
is "measured" only when the full map (all `_PROFILES` anchors and the
`_BUILD5_ANCHORS` families) has same-session interleaved numbers, layer
census, parity and the hardware fingerprint recorded.

| Generation | Example cards | Compute capability | Baked map status | Measured by / evidence |
|---|---|---:|---|---|
| Turing | RTX 20xx | 7.5 | unmeasured | wanted |
| Ampere | RTX 30xx / RTX A | 8.6 / 8.0 | unmeasured | wanted |
| Ada | RTX 40xx | 8.9 | **RTX 4060 Ti baseline only** | 2026-12-21 same-session `_PROFILES` table rerun (`table-2026-12-21.jsonl` + `trt-rtx-arch-ab.jsonl`) + PReLU example; level-5 `_BUILD5_ANCHORS` older dataset not re-measured |
| Blackwell | RTX 50xx | 12.0 | unmeasured | wanted |

How to fill a generation row:

1. Record `gpu_name`, `compute_capability`, `driver_version`, `cuda_version`,
   `tensorrt_version`, `torch_tensorrt_version` and `flavor` in the benchmark
   record (the local `gpu-profile.json` hardware fingerprint already keys on
   these fields).
2. Run the full anchor matrix for that generation (not only Compact) under the
   GPU lock, with same-session interleaved rounds, layer census and parity.
3. Store machine-specific results in `gpu-profile.json`; if the generation's
   numbers should become defaults, add its rows under
   `preflight._GENERATION_PROFILES["<generation>"][arch]` (the base `_PROFILES`
   table stays as the fallback for every generation/arch without an entry).
   Until then, use the profile overrides or the `build_scale` /
   `runtime_scale` calibration hooks.
4. Do not infer tactics from the card name: inspect the built plan with
   `inspect_plan.py` and record the layer/fusion census for that generation.

## TensorRT stack update gate

Any change to:

- `torch`, `torch_tensorrt`, `torch-tensorrt-rtx`, `tensorrt`, `tensorrt_rtx`
  or their `_cu13_*` libs/bindings versions;
- `runtime/manifest.json`, `runtime/locks/**`, `src/runtime/manager.py` or the
  vendor-root layout under `vendor/` (including manifest authoring or lock
  regeneration via `scripts/build_runtime_locks.py --check`, and legacy
  migration through the explicit RuntimeManager cleanup list);
- the model graph handed to TensorRT (including activation rewrites such as
  `nn.PReLU` → `relu(x) + slope * min(x, 0)`);
- engine naming/caching, precision, optimisation/tiling level, or the
  runtime-selection/preflight/level maps;

requires a benchmark gate before merge:

1. Record the exact stack versions and vendor roots (`stack_versions`,
   manifest stack pins in `runtime/manifest.json`, `trt_flavor`).
2. Build cold and warm-cache engines for the standard and RTX stacks where
   applicable; record build time separately from per-frame time.
3. Run the same-session interleaved comparison (≥3 rounds) for **every anchor
   in `preflight._PROFILES`** (all architectures/parameter buckets, including
   SwinIR/DAT where a standard build is currently absent — state that
   explicitly), plus the `_BUILD5_ANCHORS` level-5 families and at least one
   unmeasured/fallback family. Do not update the map from a Compact-only run.
4. Check layer census and fusion:
   - `inspect_plan.py` or the engine inspector for layer count and names;
   - verify the expected fused kernels (for example `__myl_CorrMulLtSele`
     versus separate `__myl_MulLtSele` PReLU layers).
5. Check output parity against the previous/reference engine on a spread
   sample (worst-frame >8-level share, bit-identical when the rewrite is
   algebraically exact).
6. Update the relevant anchors (`_PROFILES`, `_BUILD5_ANCHORS`, or the local
   `gpu-profile.json` if the measurement is machine-specific) only from the
   recorded same-session numbers, and record the result in the project
   evidence/investigation trail and in the queue task. A stack bump with no
   recorded benchmark is not merge-ready.

### Worked example: TensorRT-RTX PReLU (2026-12-21)

This is one model/matrix cell, not a substitute for the full map gate.

NVIDIA/TensorRT-RTX issue #52 confirmed that TensorRT-RTX 1.7.1.116 and
1.8.2.18 do not fuse per-channel `nn.PReLU` into the preceding convolution;
standard TensorRT 11.4 does. The upstream workaround rewrites
`nn.PReLU` before export as:

```python
prelu(x) = relu(x) + slope * min(x, 0)
```

Measured on the RTX 4060 Ti (RealESRGAN Compact 36k, 854×480, fp16, opt-5,
tiling full, 10 warmup + 40 timed runs, 3 interleaved rounds):

| Stack | Arm | Layers | Median ms/frame |
|---|---|---:|---:|
| Standard TensorRT 11.4.0.106 | `nn.PReLU` | 23 | 9.68 |
| TensorRT-RTX 1.7.1.116 | `nn.PReLU` | 42 | 18.08 |
| TensorRT-RTX 1.7.1.116 | `relu + slope * min(x, 0)` | 25 | 10.32 |
| TensorRT-RTX 1.8.2.18 | `nn.PReLU` | 42 | 16.05 |
| TensorRT-RTX 1.8.2.18 | `relu + slope * min(x, 0)` | 25 | 7.94 |

The workaround output was bit-for-bit identical to the `nn.PReLU` engine on
both RTX versions. On standard TensorRT the rewrite is **not** a win: it
produced 61 layers instead of 23 and was not bit-identical, so the rewrite is
RTX-only. RVE wires the rewrite in the RTX build path only
(`backend/rve_backend/pytorch/prelu_rewrite.py`), tags the engine identity with
`prelu-min-relu` so old unfused caches are not reused, and exposes
`RVE_NO_PRELU_REWRITE=1` as the A/B control. The 10.32 ms row above is from
that earlier single-cell PReLU comparison; the full same-session 2026-12-21
preflight rerun baked into `_PROFILES` above supersedes it (Compact standard
9.125 ms vs RTX 10.426 ms, builds 30.295 s vs 1.125 s). This is exactly why the
gate requires both the layer census and the parity check, not only a
millisecond number.

## Tooling

The shared optimisation/evidence tools live in the standalone harness repo:

**https://github.com/Loganavter/llm-opt-harness**

The harness works against an explicit RVE checkout via `RVE_ROOT` (or
`--rve-root`). Relevant entry points:

| Tool | What it does |
|---|---|
| `harness/model/esrgan-compact/scripts/prelu_form_ab.py` | Acceptance + interleaved timing for a set of TensorRT plans in one session: picture statistic against the reference, then alternating timing rounds and medians. |
| `harness/model/esrgan-compact/scripts/compare_plans.py` | Runs two TensorRT plans on the same frame and reports the picture difference in levels. |
| `harness/model/esrgan-compact/scripts/inspect_plan.py` | Per-layer time, kernel/tactic name and whether PReLU fused in a built plan. |
| `harness/model/esrgan-compact/scripts/prelu_form_rewrite.py` | Rewrites ONNX `PRelu` into a fusion-friendly algebraic form (use `mul_relu`; `relu_add` is intentionally not PReLU and exists only as a negative control). |
| `harness/model/esrgan-compact/scripts/probe_prelu_forms.py` | Builds/times PReLU forms directly. |
| `harness/model/esrgan-compact/scripts/probe_build_stability.py` | Measures TensorRT build-time stability and tactic behaviour. |
| `harness/README.md`, `harness/model/esrgan-compact/docs/FRAME-BUDGET.md`, `harness/AGENTS.md` | Harness model, record rules, worked examples and the A/A protocol. |

Typical plan-level parity + timing check:

```bash
python3 harness/model/esrgan-compact/scripts/prelu_form_ab.py \
  --ref reference_fp16.plan \
  --arm candidate=candidate_fp16.plan \
  --frames /path/to/raw/rgb24/frames \
  --width 854 --height 480 --rounds 3 --iters 40
```

Plan census:

```bash
python3 harness/model/esrgan-compact/scripts/inspect_plan.py candidate_fp16.plan --width 854 --height 480
```

For stack-level or graph-level work that builds the engine through RVE's own
`TorchTensorRTHandler`/`UpscaleModelWrapper` path, the same rules apply: run
the engine builds under the GPU lock, time via the deserialized TRT plan
(`execute_async_v3`) or the app's CUDA events, interleave the arms in one
session, and record the build time separately. The RTX 4060 Ti PReLU
measurement above used that pattern and is the reference shape for a stack
comparison.

## Recording a benchmark

A benchmark note or investigation row should state at least:

- commit / branch, date and operator;
- GPU and driver, CUDA, torch, torch-tensorrt(-rtx), TensorRT/TRT-RTX versions;
- vendor-root layout and model/engine paths;
- model, input resolution, precision, optimisation/tiling levels, build cache
  state;
- instrument (TRT plan `execute_async_v3`, CUDA events, app phase counter),
  warmup count, timed count, number of rounds and statistic (median of round
  medians);
- layer census / fusion result and picture parity result (worst-frame share,
  max diff, bit-identical yes/no);
- uncovered scope.

If a number comes from a different session, card, model, precision or
instrument than the baseline, label it as a smoke test or re-measure in the
same session. When in doubt, do not compare — re-run.
