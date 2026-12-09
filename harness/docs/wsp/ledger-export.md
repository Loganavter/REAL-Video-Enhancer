<!-- GENERATED FILE - do not edit by hand.
     What: one markdown export of the evidence index - current verdicts, records, legacy claims,
           and the path of every evidence file (no bodies: the page stays a reviewable size).
     Regenerate, from the repository root:
       python3 -m harness.cli db build && python3 -m harness.cli db export-md
       (the default target is harness/docs/wsp/ledger-export.md; --no-evidence keeps paths only)
     This is a SNAPSHOT, not a gate: its counts describe the corpus at the last rebuild, and the
     files under harness/docs/wsp/ are truth if they disagree with it.
     Cite it by section heading or record id, never by line: a rebuild moves the lines.
-->

# RVE evidence index - export

Generated from `harness/docs/wsp/ledger.db` (1728 records, 213 claims, 50 verdicts: 34 current, 15 superseded, 1 refuted).

This is a snapshot. The source of truth is the files - `harness/docs/wsp/verdicts.yaml`, `harness/docs/wsp/verified/records/*.jsonl`, `harness/docs/claims-*.txt` - and the index is rebuilt from them with `python -m harness.cli db build`. A verdict marked *superseded* is kept only so that the replacement can be followed; do not cite one.

## Current state, by lane

### engine

**engine-vs-model-uncertain** (2026-11-18) - *fp16 TensorRT engine (topt 5, tiling full) against the torch fp16 model, BD Violet*

> The fp16 engine's own deviation from the weights is 0.055-0.087% of pixels above 8 levels on two frames once both sides are pushed through the same 4:2:0 round trip - under the bar, but not zero, and 3-10x larger than the int8 body's deviation on the same frames. Whether that is TRT's tactics, fp16 accumulation or the head pad is not measured.

Evidence: `harness/model/esrgan-compact/pages/int8-scales-bd.txt`

**OPEN:** Which term: tactic family, accumulation precision, or the padded head. Answerable by building the same graph with fp32 accumulation and comparing, which nobody has done.

**b3-prelu-forms** (2026-11-17) - *synthesized 16-block graph, C=32 and C=64, 1920x1080 fp16, opt 5, 8 GiB workspace*

> At C=32 the PReLU fuses (19 myelin, 23.51 ms); the a*x+(1-a)*relu rewrite fuses too and is 6% slower (25.06 ms); scalar-slope LeakyReLU breaks fusion (26.89 ms). The C=32 build is bimodal - 39.23 / 39.29 / 20.95 ms from one ONNX - while C=64 is stable at 46.80 ms (probe) and 48.4-51.4 ms (real checkpoint, three builds).

Evidence: `harness/docs/wsp/verified/prelu-forms.txt`

**streams-no-overlap** (2026-11-17) - *two independent TRT contexts, two streams, 1920x1080 fp16*

> A second stream buys 1.001x of throughput on both a 87.9 ms split plan and a 54.0 ms fused one, with SM at 100% and 155-162 W of a 165 W cap: no overlap, so the strips proposal cannot pay its halo tax.

Evidence: `harness/docs/wsp/verified/streams.txt`

**pyramid-budget** (2026-11-17) - *whole 16-boundary body, 1080p and 4K, CPU arithmetic*

> The L2 reuse buffer is 7.5 MB at 1080p and 15.0 MB at 4K, both inside 32 MiB, but the fp16 compute floor (33.1 / 132.2 ms) sits above the unabsorbed DRAM time (29.5 / 118.0 ms), so absorbing the traffic cannot raise the roofline: 1080p is 56.8 ms measured against a 33.1 ms floor = 1.72x whatever L2 does.

Evidence: `harness/docs/wsp/verified/pyramid-budget.txt`

### int8

**int8-graph-launcher** (2026-11-17) - *CUDA graph over 16 int8 launches, head and tail leading out of the graph*

> The 16-launch chain is bit-exact under one CUDA graph capture, with the fifth contract (the capture runs on torch's stream) satisfied.

Evidence: `harness/model/esrgan-compact/pages/int8-block.txt`

**trt-int8-rate-79** (2026-11-17) - *TRT plan c2x_int8_fp16heads.plan, 84 layers, 22 reformat, 19 pointwise*

> The TRT int8 plan's convolutions run at a median 79.2 TOPS (min 76.2, max 119.7 over 18 conv layers), and the plan takes 67.67 ms/frame. This is the TRT two-pass build, NOT our kernel.

Evidence: `harness/model/esrgan-compact/pages/int8-tactics.txt`

**int8-hop-row-reuse-dp4a** (2026-12-07) - *a dp4a CUDA probe of one hop over frame 169's codes (1080p, 36 KiB smem for repacked weights); the reference arm gathers 9x64 B per output, the reuse arms compute F=2/4/8 vertical outputs per thread with each input row loaded once*

> Row reuse is bit-exact and 1.6x SLOWER in dp4a: 13.840 / 14.231 / 13.959 ms for F=2/4/8 against 8.785 ms for the 9-gather reference, with 0 of 2.07 M codes differing from a same-epilogue reference. The predicted 1.5-2.4x load reduction therefore does not reach the wall clock in this formulation: dp4a is arithmetic-bound (ncu compute 59%, L1/TEX 72%, DRAM 12.7%), unlike the shipped tensor-core kernel (L1/TEX 77%, DRAM 59%).

Evidence: `harness/model/esrgan-compact/pages/int8-hop-row-reuse.txt`

**int8-probe-population-shifts** (2026-11-18) - *backend/src/utils/Int8Probe.py through RenderVideo._probe_int8_fit, one BD clip, 2026-11-18*

> The probe's numbers are not a function of the clip alone: on BD Violet it reads engine 0.082% / composition 0.266% / peak 25 on 7 pairs in an fp16 run and engine 0.688% / composition 0.918% / peak 68 on 7 pairs in an int8-forced run, and the Chainsaw cuts are probed on 4 and 2 pairs. Both readings are deterministic inside their configuration.

Evidence: `harness/docs/wsp/verified/gate-bd.txt`

**OPEN:** ANSWERED 2026-11-19 by reading the code, not by measuring it: `RenderVideo` assigns `upscaleOption.int8Fit` BEFORE the probe runs and passes that same object as `engine_ref`, so on a forced int8 run the "fp16 reference" IS the int8 body - the two readings are two populations by construction, and the int8-forced one is int8 against itself. Consequence: the certification is withdrawn from the evidence chain and the probe keeps only its calibration job (int8-certification-withdrawn). The arithmetic of the 0.082 -> 0.688 difference was not re-measured.

**int8-body-hop** (2026-11-17) - *body_kernel (our Triton int8 conv + per-channel PReLU + per-channel requant), 1920x1080, swept BLOCK_M and warps*

> One hop is 1.82 ms at BLOCK_M 256 with 4 warps (84 TOPS), 2.38 ms at 128/4 and 4.06 at 64/4; BLOCK_M 512 with 4 warps collapses to 79 ms/hop (register pressure). The 16-hop chain with the per-layer tensors precomputed is 29.07-29.64 ms.

Evidence: `harness/model/esrgan-compact/pages/int8-window.txt`

**int8-split-calibration** (2026-11-17) - *calibration coverage, per-title composition*

> Calibration must be split per title: single-set calibration mis-states composition by 20x, and by 7.5x on the second title. This is a correctness condition, not a tuning knob.

Evidence: `harness/model/esrgan-compact/docs/REPORT-int8-lane-2026-11-16.md`

**int8-hop-csplit** (2026-11-19) - *one hop of the int8 body on its own codes (frame 169), 64 output channels split across CTAs, three interleaved rounds, medians of rounds 2+, 1920x1080*

> Splitting the 64 output channels across CTAs - the last occupancy lever Triton can express on this kernel - loses in every arm: 2 x 32 ch reads 2.632 ms against 1.591 ms for the shipped 64 ch per CTA (-65.4%) at 4 warps and 2.058 ms at 2 warps (-29.3%), and 4 x 16 ch collapses to 4.387 ms. All arms produce identical codes (0 of 132.7 M differ), so this is one schedule against another.

Evidence: `harness/model/esrgan-compact/pages/int8-hop-csplit.txt`

**int8-hop-index-arith** (2026-12-07) - *one hop of the int8 body, 64 channels, BLOCK_M 128, 4 warps, 1920x1080 padded buffers, frame 169 of BD Violet, three addressing arms in one process*

> The hop's ~0.59 ms/launch constant is NOT the index arithmetic: making W a tl.constexpr reads 1.6591 ms against 1.6865 (1.017x) and a 2-D tile with no division 1.6681 (1.011x), both flipping sign across rounds while the same arm moves 13%; codes are identical (0 of 132.7 M). The constant is the launch ramp and the memory system, not `rows // W`.

Evidence: `harness/model/esrgan-compact/pages/int8-hop-roof.txt`

**int8-hop-l1-bound** (2026-12-07) - *one launch of the shipped hop_padded_kernel on frame 169's codes, 1920x1080, BLOCK_M 128, 4 warps, halo buffers, ncu 2026.4.0 sections SchedulerStats / WarpStateStats / MemoryWorkloadAnalysis*

> The hop is L1/TEX-throughput bound: L1/TEX 77.06% is the busiest pipe against DRAM 59.15% and L2 46.81%, with an L1 hit rate of 22.07% and an L2 hit rate of 91.41%; 57.47% of cycles have no eligible warp and 0.75 of 3.96 active warps are eligible, at 9.30 cycles per issued instruction. The loads are already vectorised (20 ld.global.v2.b32 + 6 ld.global.v4.b32, 4 st.global.v4.b32 in Triton's own PTX for this kernel).

Evidence: `harness/model/esrgan-compact/pages/int8-hop-ncu.txt`

**int8-window-measured** (2026-11-17) - *our Triton int8 chain (6 of 16 hops on the three-accumulator kernel, 10 on the epilogue one, channels_last head/tail), 1920x1080, gate off, no encoder, calibration on 9 frames, accuracy on 4*

> The window is 36.19 ms = 27.63 fps against a same-process fp16 TensorRT plan at 48.94 ms = 20.43 fps (1.35x this draw, 1.41x on an earlier one - the fp16 plan read 48.94-55.61 ms across today's runs). The 16-hop chain is 30.48 ms; head+quantise 1.60; tail+residual 5.78. Accuracy: worst of 4 frames 0.09169% against the 0.1% bar, all four held out of the calibration set.

Evidence: `harness/model/esrgan-compact/pages/int8-window.txt`

**OPEN:** The peak is 55 levels against the proposed bar of 20, and every configuration measured landed between 29 and 55; the share bar passes, the peak bar does not. The sample is four frames (the bar's minimum is two) - the 13-19 frame spread the protocol asks for is not measured here. POPULATION NOTE 2026-12-07: both numbers (0.09169% and peak 55) are the LAB pipeline's - per-channel grids, nine calibration frames, the pre-head-fusion build. The shipped app path reads 0.000229% share and peak 9.87 on the same four held-out frames (the control in verdict int8-smoothing, page int8-smoothing.txt). Quote this verdict's numbers as the lab's, never as the product's.

**int8-asymmetric** (2026-11-17) - *our Triton kernel, asymmetric quantisation with the zero-point folded into the bias*

> Asymmetric (uint8) quantisation is implemented in our kernel - zero-point folded into the bias - and measured: 0.102% at peak 32 against 0.058% at peak 37.

Evidence: `harness/model/esrgan-compact/pages/int8-block.txt`

**int8-triton-block** (2026-11-17) - *our Triton kernel, one conv+per-channel-PReLU+requant block, 1920x1080*

> 1.91 ms and 79-80 TOPS for one 64->64 3x3 block with the per-channel slope AND a per-channel output scale in the epilogue, bit-exact against the int32 reference.

Evidence: `harness/model/esrgan-compact/pages/int8-block.txt`

**int8-restart-under-gate** (2026-11-17) - *shipped configuration, temporal gate on, tilesize=0*

> With tilesize=0 the gate creates no tile_upscaler, the body branch is reachable, and int8 starts under the gate (int8Fit=int8). The old "--no_temporal_reuse is a precondition" is refuted.

Evidence: `harness/model/esrgan-compact/docs/REPORT-int8-lane-2026-11-16.md`

**int8-hop-halo-chain** (2026-11-19) - *the 16-hop int8 chain with zero-haloed buffers, RVE_HOP_HALO=1 (the default since 2026-11-19), 382 MB of padded buffers, BD Violet 1920x1080*

> The halo is a property of the store address, not a copy: every hop writes into the next hop's padded buffer at a (+1, +1) offset, so no hop carries a bounds mask and only the border is zeroed, once per frame (0.080 ms). The chain reads 25.795 ms against 26.485 ms (-0.690 ms) with identical codes (0 of 132.7 M), the render is byte-identical on 494 frames, and in the app it is -0.99 ms/frame (-2.9%) in 3 of 3 interleaved rounds.

Evidence: `harness/model/esrgan-compact/pages/int8-hop-halo-chain.txt`

**int8-head-fusion** (2026-11-20) - *the 3 to 64 head convolution of the int8 body, BD Violet 1920x1080, RVE_HEAD_FUSED=1 (the default since 2026-11-20)*

> The head convolution, its bias, the PReLU and the int8 requant run in one kernel that writes the int8 codes: 5.658 ms as shipped (cuDNN conv plus a separate PReLU plus the quantise pass) against 0.662 ms, and 0.00018% of pixels above 8 levels with peak 13 on the 494-frame pair.

Evidence: `harness/model/esrgan-compact/pages/int8-head-fusion.txt`

**int8-body-vs-model** (2026-11-18) - *the app's Triton int8 body against the model's own fp16 output (torch), RGB, no colour pipe on either side; BD Violet, 7 frames spread over the clip, 2026-11-18*

> Against what the weights actually compute, the int8 body is 5-25x under the 0.1% bar: 0.01684, 0.01519, 0.00505, 0.00914, 0.01917, 0.00762 and 0.00442% of pixels more than 8 levels off on frames 29, 44, 100, 169, 274, 400 and 460. The fp16 TensorRT engine, measured the same way and pushed through the same 4:2:0 round trip, sits at 0.055-0.087% on the two frames tested - under the bar, but 3-10x further from the weights than the quantised body. The earlier "int8 fails" numbers (0.42-0.53%) were body-against-ENGINE on delivered files, so they carry the engine's deviation plus the colour pipe, not the quantiser's.

Evidence: `harness/model/esrgan-compact/pages/int8-scales-bd.txt`

**int8-certification-withdrawn** (2026-11-19) - *the app's own int8 probe (backend/src/utils/Int8Probe.py, RenderVideo._probe_int8_fit), all render paths*

> The probe's certification is withdrawn from the evidence chain, and the probe ships as calibration only. Two reasons, both on the record: its pair set and its reference are not a function of the clip (int8-probe-population-shifts - a forced verdict sets `upscaleOption.int8Fit` before the probe reads it, and that object is the probe's own `engine_ref`, so a forced run measures int8 against int8), and in the shipped path the verdict decided nothing, because the Fast preset forces int8 and the value is overwritten after the probe returns. What stays is the calibration: per-layer scales measured on the video being rendered, without which the body fell back to a single frame and read 0.566% instead of 0.050%. The picture is judged on renders (gate_sweep on the encoded pair, 494/494 and 539/539 frames identical in the A/A), not by this module. The withdrawn half cost 33.37 s of a 62.67 s probe.

Evidence: `harness/model/esrgan-compact/pages/int8-probe-cost-2026-11-19.txt`

**OPEN:** A future certificate needs its pair set to be a function of the clip alone and its reference to be the engine the render actually falls back to, and it needs to be worth 33 s of startup - none of the three is established. Note that 125 records in the corpus carry the probe as their instrument and are no longer load-bearing. What still runs in-product is the BODY's own first-frame certificate (`body.certify(frame)` in UpscaleTorch), and it is not a certificate either: n=1, and it read 0.00000% on every int8 run of 2026-11-18 while the whole-clip number on the same clip is 0.53% - the exact "one frame is a smoke test" trap. Filed as rve-body-first-frame-certificate-2026-11-19.

**int8-wall-product** (2026-12-07) - *the app's own render loop, 2x-Futsuu-Anime, LR 1920x1080 -> 4K, null sink, reuse off, arms alternating inside each round, one session per quote, RTX 4060 Ti*

> int8 buys 1.4-1.7x of wall clock per frame in the product, session-dependent: 1.40x and 1.48x (11-19, Violet and Chainsaw), 1.55x (11-19, Violet, int8-wall-final), 1.68x (2026-12-07, Violet: 60.89 -> 36.28 ms, pairs 1.606 and 1.761). The saved time is 15-25 ms per frame on this clip; the fp16 and int8 arms both move 10-15% between sessions, so the quotient is quoted per session and never pooled.

Evidence: `harness/model/esrgan-compact/pages/int8-wall-defaults.txt`

**int8-body-built-before-calibration** (2026-11-19) - *the app's render path, int8 body, reuse off, BD Violet, lossless ffv1 renders*

> The certificate's fp16 reference called the upscaler, the upscaler built the int8 body, and the body - having no calibration frames yet - calibrated on one frame. The 24 spread frames arrived afterwards and went nowhere. That is the whole of the 0.45050% picture difference between certificate-on and certificate-off renders (356 of 494 frames above the bar, peak 60): not a warm-up or allocation effect, which two purpose-built arms failed to reproduce (0.45050% and 0.41998%), and not numerical instability in the conv or the grids, which measured 0.00000% across allocation and warm-up states. Single-frame calibration is the known-bad case: 0.116% composition against 0.006% for a spread sample. Fixed by refusing to build the body without calibration frames, with the probe's reference falling back to the torch model when the upscaler refuses; after the fix the certificate-on and certificate-off renders agree to 0.00318% with ZERO frames above the bar, and certificate-off is bit-identical to what it was before the fix.

Evidence: `harness/model/esrgan-compact/pages/int8-calibration-ordering.txt`

**OPEN:** Every app-measured int8 content number in this corpus was taken with the certificate present, i.e. with single-frame calibration, so those numbers describe a configuration that no longer exists - they need re-taking (rve-int8-picture-remeasure-2026-11-19). The model-referenced numbers (body vs model 0.004-0.019%) came from scripts/ and calibrate explicitly, so they stand.

**int8-tail-epilogue** (2026-11-20) - *the int8 tail of the 2x Compact family (a plain nn.PixelShuffle(2) whose output is 3*r*r = 12 channels), BD Violet 1920x1080 to 4K, RVE_TAIL_SHUFFLE=1 (the default since 2026-11-20)*

> The tail convolution, the pixel shuffle and the residual run in ONE kernel and the render is byte-identical: 0 of 24,883,200 values differ, and all 494 delivered frames are identical between the two arms. The kernel reads 0.883 ms against 2.704 ms for conv-then-shuffle-then-residual isolated (-1.821 ms, -67%), and -0.80 ms/frame in the app (39.35 to 38.55 ms, median of 3 interleaved rounds).

Evidence: `harness/model/esrgan-compact/pages/int8-tail-epilogue.txt`

**int8-hop-g3** (2026-11-18) - *the lab pipeline (harness/model/esrgan-compact/scripts/int8_pipeline.py --kernel g3), three int32 accumulators with three weight scales per output channel applied after the loop, 6 of 16 hops at BLOCK_M 128, 1920x1080*

> Per-row weight scales are affordable if the accumulation stays in int32: three accumulators (one per kernel row), converted only after the loop, take the worst held-out frame from 0.114% to 0.0917% for 2.63 ms on those hops instead of 1.82, i.e. +1.3 ms on a 30.5 ms chain. The same kernel on all 16 hops reads 0.066% at 42.1 ms.

Evidence: `harness/model/esrgan-compact/pages/int8-window.txt`

**int8-epilogue-fold** (2026-11-20) - *the prologue hop kernel (body_prologue_kernel, i.e. RVE_HOP_HALO=0), 16 hops, 64 channels, BLOCK_M 128, RVE_INT8_EPILOGUE_FOLD=1 against 0, BD Violet 1920x1080*

> Folding the epilogue's per-element divide into the incoming rescale (k = w_scale/out_scale and c = bias/out_scale, valid because PReLU is homogeneous of degree one) is faster in 8 of 8 rounds: 1.832 to 1.772 ms per hop (-0.060, -3.3%) and 29.480 to 28.825 ms per chain (-0.655, -2.2%) isolated - but the size does NOT reproduce across sessions (-0.255 ms in an earlier 4-round session, -0.16 ms on the in-app phase counter, -0.22 ms on the render loop).

Evidence: `harness/model/esrgan-compact/pages/int8-epilogue-fold.txt`

**int8-smoothing** (2026-12-07) - *the shipped int8 body (fused head, 16 zero-halo hops, int8 tail with shuffle+residual), BD Violet, four held-out frames 29/44/274/400, calibration on the clip's 24 frames, body against the torch fp16 model*

> SmoothQuant-style activation smoothing HURTS this body: worst-frame share 1.424154% and peak 29.07 at alpha 0.5, 0.129762% and 19.3 at alpha 0.3, against 0.000229% and peak 9.87 with the knob off (bars 0.1% and 20). One `s` vector derived from the first hop and reused at every hop is algebraically exact but mis-scaled for the later hops.

Evidence: `harness/model/esrgan-compact/pages/int8-smoothing.txt`

### reuse

**cone-budget** (2026-11-17) - *16-layer body, changed square r=5..40 px, cone halo (17-L) per layer*

> The cone is 2.54x less work than the cylinder at r=5 and 2.12x at r=10 (1-D control reproduces the ledger's 2.00x), but sixteen launches cost 0.08 ms while the work at r<=20 is below that: the prize is 0.08-0.27 ms instead of a 56.8 ms re-render, not a ratio on the engine.

Evidence: `harness/docs/wsp/verified/cone-budget.txt`

**OPEN:** Phase 2 needs a region-level certificate, which does not exist: the gate's veto is frame-level, and the seams between a recomputed cone and a reused neighbourhood are the artifact class that made tile reuse read 0.287%.

**reuse-ships-on-with-correction** (2026-11-20) - *PRODUCT decision, 2026-11-20, owner order ("turn it on by default, with the corrections")*

> The temporal reuse gate is ON by default and a reused frame is emitted with the frequency-split recursive correction. The owner judged the measured residual imperceptible (reuse-residual-imperceptible) and ordered the default flipped; the correction moved from the measurement scripts into the render loop (backend/src/utils/TemporalCorrection.py) and reproduces the lab: 3 of 124 frames over the 0.1% bar on the held-out cut, worst 0.1977% against the lab 0.2001%, median difference 0.002 pp over the reuses, and every frame that was not reused is bit-identical to the ungated render. Cost inside the loop 0.49 ms/frame (0.79 ms per reused frame); the gate is worth 1.98x on the render loop with the product encoder, 1.87x with the correction.

Evidence: `harness/docs/wsp/verified/reuse-decision-statistic.txt`

**e37-reachability** (2026-11-17) - *app's temporal gate, Violet 20 s and Chainsaw Man 20 s, 1920x1080, chain certified per clip*

> The premise of rve-hr-reference-cache ("the gate stores ONE reference") is stale: the gate keeps a chain and certified depth 4 on Violet (p90 1.85/4.66/6.98/9.61 against a limit of 12, monotonically worse) and depth 3 on Chainsaw (0.73/0.69/0.66, better by 0.07 units out of 12). On the clip where more references help, the gain is 0.6% of the certification budget, and the reuse there (100/481 = 20.8%) is limited by the threshold rather than by reachability.

Evidence: `harness/model/esrgan-compact/pages/int8-live.txt`

**gate-exceeds-bar-on-bd** (2026-11-18) - *auto gate, default luma cell, BD 1080p24 h264 stream copy of Chainsaw Man ep.01 (calm shot, 539 frames), 2026-11-18*

> Where the luma gate engages on BD material it exceeds the acceptance bar: 0.52379% of pixels more than 8 levels off on the worst frame (219), 17 of 539 frames above 0.1%, worst 64 px block mean 11.15. The gate engaged there because the material is calm (noise floor 1.00 against the 1.5 refusal limit), chain 4, 138/539 = 25.6% reused. On the Violet shot the same cell refuses and the render is bit-identical to the ungated one on 494/494 frames.

Evidence: `harness/docs/wsp/verified/gate-bd.txt`

**reuse-correction-limit** (2026-11-20) - *investigation outcome of the reopened reuse lane, 2026-11-20; the PRODUCT decision stands - the gate ships off by default*

> The correction this lane now has is measured, and so is its limit. Frequency split + recursive correction (low-pass at gain 1, high-pass at 1.35 on flat static blocks, per channel) reads 0/130 over the 0.1% bar at texture 1.001 on the calibration clip and 3/124 at 1.021 on the held-out one, at 2.428 ms per frame - shippable cost, and safe on the population the gate engages on held cels. The three remaining are not a ranker failure and not a geometry failure: they are the frame's moving detail, which a 1080p residual cannot move at 4K. The codec's own motion field is measured against the exact frames that fail and does not reduce the residual at any reference (medians -8.1% at the reuse depth, -13.45% at the codec's own anchor), and a DIS flow from the frame the gate actually holds fails on the same frames (4/124), so the geometry axis is closed. The failures sit in a border band where two consecutive freshly rendered frames already differ by more than the bar allows. No cheap statistic separates them (worst LR delta 17-62 levels on the failures against 54 on passing frames), so predicting them would mean predicting the network's 4K output from the 1080p frame.

Evidence: `harness/docs/wsp/verified/reuse-mv-reference.txt`

**reuse-residual-imperceptible** (2026-11-20) - *owner judgement on the quality question of the reopened reuse lane, 2026-11-20; does NOT by itself change reuse-gate-shelved (the gate still ships off by default until the owner says otherwise)*

> The residual of the shipped correction is imperceptible. The owner looked at the 1:1 crops of every frame that sits over the 0.1% pixel bar (18, 21, 22, 56 of the 960 s cut) and judged the difference to be at the level of an unnoticeable error. Three measurements agree from three directions: (a) the failures decompose by content - frames 18/21/22 carry 0.09-0.22% detail (a white flash whose only picture is a 1-2 px border line, which is what the 0.10-0.20% share is made of) while frame 56 carries 1.45% detail and reads a 21/255 line-art softening; (b) VMAF (4K model) reads 100.0 on all seven frames 16-22 for the correction, against 97.7-98.6 for the hevc_nvenc cq18 delivery encode and 96.0-100.0 for the verbatim skip - so the perceptual metric is blind to the correction while it sees both alternatives; (c) a blind A/B at 3-4x on the worst block could not separate the correction from the fresh render (12/17/54 no call, 18/21 called backwards, 56 correct without confidence).

Evidence: `projects/rve/docs/notes/PRIOR-ART-reuse-detail-2026-11-20.md`

**noise-floor-rises-on-bd** (2026-11-18) - *the auto gate's noise-floor statistic, 16-frame calibration window, same shot at two bit rates, Violet Evergarden ep.01 and the calm Chainsaw Man ep.01 shot, 2026-11-18*

> The noise floor RISES when the 4 Mbps re-encode is replaced by the BD: Violet's same shot reads 1.23 at 4.038 Mbps and 1.67 at 37.715 Mbps; Chainsaw's calm shot 0.66 against 1.00. The 1.5 refusal limit sits between Violet's two numbers, so the re-encode's smoothing is what let the gate engage on that shot - 69.8% reuse there, 0% on the BD. This is the opposite of what the re-measurement row expected ("expect the noise floors to fall").

Evidence: `harness/docs/wsp/verified/gate-bd.txt`

## Superseded and refuted - do not cite

| verdict | status | replaced by | scope |
|---|---|---|---|
| `e17-prelu-rewrite` | superseded | `b3-prelu-forms` | TRT graph, C=64, 2026-11-15 |
| `gate-exceeds-acceptance-bar` | superseded | `gate-exceeds-bar-on-bd` | the app's shipped fp16 render, Chainsaw Man 20 s, 1920x1080 -> 2160p, auto gate (mean_abs, threshold 4.0, chain 3, 100/481 frames reused) against the same clip with --no_temporal_reuse |
| `int8-composition-d2` | superseded | `int8-d2-owner-split` | composition at the depth the gate serves, two titles, 6 pairs each |
| `int8-d2-owner-split` | superseded | `int8-fails-on-bd` | the app's own int8 fit probe, Chainsaw Man 20 s and Violet Evergarden 20 s at 1920x1080, three sample sizes (8 / 12 / 16 test pairs) |
| `int8-fails-on-bd` | superseded | `int8-body-vs-model` | the Triton int8 body, per-tensor activation scales, BD 1080p24 stream copy of Violet Evergarden ep.01, 494 frames, reuse off and channel-max forced, 2026-11-18 |
| `int8-live-verdicts` | superseded | `int8-fails-on-bd` | the app's own int8 fit probe (backend/src/utils/Int8Probe.py), three clips, 1920x1080, gate on |
| `int8-peak-unmet` | superseded | `int8-fails-on-bd` | the measured int8 chain family (epilogue and three-accumulator kernels), 1920x1080, 4 held-out frames |
| `int8-picture-depends-on-warmup` | superseded | `int8-body-built-before-calibration` | the app's render path (RenderVideo probe -> Int8Body), int8 body, reuse off, ffv1 sink, BD Violet |
| `int8-probe-f-total` | superseded | `int8-certification-withdrawn` | certification probe, per-title, full price on video |
| `int8-window` | superseded | `int8-window-measured` | model window (engine, no encoder), one process, 1920x1080, session stage4 |
| `model-exactly-one-route` | superseded | `int8-graph-launcher` | MODEL.md section 6, "distance to 2x" |
| `report8-no-temporal-reuse` | refuted | `int8-restart-under-gate` | REPORT-int8-lane-2026-11-16 section 8, launch precondition |
| `reuse-gate-reopened` | superseded | `reuse-correction-limit` | investigation only, reopened by explicit owner order on 2026-11-19; the PRODUCT decision in reuse-gate-shelved stands unchanged (frame skipping ships off by default) |
| `reuse-gate-shelved` | superseded | `reuse-ships-on-with-correction` | product roadmap decision, 2026-11-18 |
| `summary-lower-precision-closed` | superseded | `int8-triton-block` | ledger summary table, row "lower precision (INT8/FP8)" |
| `trt-int8-two-pass` | superseded | `int8-triton-block` | TRT explicit Q/DQ build, per-tensor activation scales, 2026-11-15 |

## Records

Each row is a measurement tuple: value, unit, statistic, and the population it was taken on. `of` is what the number is *of*, which is the field the old prose was missing.

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/block-mean-2x2.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 11 | levels | max | block_mean | measured | all 481 frames of Chainsaw 20 s, gated against ungated |
| R002 | 4.83 | levels | max | block_mean | measured | all 481 frames of Chainsaw 20 s, gated against ungated |
| R003 | 20.8 | % | single | reuse | measured | all 481 frames of Chainsaw 20 s, gated against ungated |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/blockmax-and-veto-cost.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 66.3 | % | single | reuse | measured | the 249 frames of the calm Chainsaw cut at 5:00, chain 2, with a secon |
| R002 | 66.3 | % | single | reuse | measured | the 249 frames of the calm Chainsaw cut at 5:00, chain 2, with a secon |
| R003 | 0 | count | sum | count | measured | the 249 frames of the calm Chainsaw cut at 5:00, chain 2, with a secon |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/cone-budget.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 18 | count | single | receptive_radius | assumed | the 16-body-conv receptive path |
| R002 | 35344 | count | single | cylinder_px | assumed | changed square r=5 (side 11 px), 1920x1080, cone halo 1 px/layer |
| R003 | 13904 | count | single | cone_px | assumed | changed square r=5 (side 11 px), 1920x1080, cone halo 1 px/layer |
| R004 | 2.542 | x | single | work_ratio | derived | changed square r=5 (side 11 px), 1920x1080, cone halo 1 px/layer |
| R005 | 0.08 | ms | single | cone_time_bound | assumed | changed square r=5 (side 11 px), 1920x1080, cone halo 1 px/layer |
| R006 | 51984 | count | single | cylinder_px | assumed | changed square r=10 (side 21 px), 1920x1080, cone halo 1 px/layer |
| R007 | 24464 | count | single | cone_px | assumed | changed square r=10 (side 21 px), 1920x1080, cone halo 1 px/layer |
| R008 | 2.12492 | x | single | work_ratio | derived | changed square r=10 (side 21 px), 1920x1080, cone halo 1 px/layer |
| R009 | 0.08 | ms | single | cone_time_bound | assumed | changed square r=10 (side 21 px), 1920x1080, cone halo 1 px/layer |
| R010 | 94864 | count | single | cylinder_px | assumed | changed square r=20 (side 41 px), 1920x1080, cone halo 1 px/layer |
| R011 | 55184 | count | single | cone_px | assumed | changed square r=20 (side 41 px), 1920x1080, cone halo 1 px/layer |
| R012 | 1.71905 | x | single | work_ratio | derived | changed square r=20 (side 41 px), 1920x1080, cone halo 1 px/layer |
| R013 | 0.094 | ms | single | cone_time_bound | assumed | changed square r=20 (side 41 px), 1920x1080, cone halo 1 px/layer |
| R014 | 219024 | count | single | cylinder_px | assumed | changed square r=40 (side 81 px), 1920x1080, cone halo 1 px/layer |
| R015 | 155024 | count | single | cone_px | assumed | changed square r=40 (side 81 px), 1920x1080, cone halo 1 px/layer |
| R016 | 1.41284 | x | single | work_ratio | derived | changed square r=40 (side 81 px), 1920x1080, cone halo 1 px/layer |
| R017 | 0.265 | ms | single | cone_time_bound | assumed | changed square r=40 (side 81 px), 1920x1080, cone halo 1 px/layer |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/control-ceiling.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 1 | count | sum | count | measured | the 481 frames of Chainsaw 20 s under the channel-max gate |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/eight-second-sweep.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.00274 | % | worst_of | share | measured | 8 s cut at 5:00 of Chainsaw Man ep01, 1920x1080 -> 2160p, gated vs ung |
| R002 | 0.00069 | % | worst_of | share | measured | 8 s cut at 5:00 of Chainsaw Man ep01, 1920x1080 -> 2160p, gated vs ung |
| R003 | 0.04989 | % | worst_of | share | measured | 8 s cut at 5:00 of Violet Evergarden ep01, 1920x1080 -> 2160p, gated v |
| R004 | 0.04496 | % | worst_of | share | measured | 8 s cut at 5:00 of Violet Evergarden ep01, 1920x1080 -> 2160p, gated v |
| R005 | 66.3 | % | single | reuse | measured | 8 s cut at 5:00 of Chainsaw Man ep01, 1920x1080 -> 2160p, gated vs ung |
| R006 | 64 | % | single | reuse | measured | 8 s cut at 5:00 of Violet Evergarden ep01, 1920x1080 -> 2160p, gated v |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/engine-fp16.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 56.26 | ms | median | frame_time | measured | /tmp/opencode/compact2x_1080p_static.plan: 1920x1080, fp16, one proces |
| R002 | 56.45 | ms | max | frame_time | measured | /tmp/opencode/compact2x_1080p_static.plan: 1920x1080, fp16, one proces |
| R003 | 55.08 | ms | median | frame_time | measured | /tmp/opencode/compact2x_1080p_static.plan: 1920x1080, fp16, one proces |
| R004 | 55.95 | ms | max | frame_time | measured | /tmp/opencode/compact2x_1080p_static.plan: 1920x1080, fp16, one proces |
| R005 | 56.3 | ms | median | frame_time | measured | /tmp/opencode/compact2x_1080p_static.plan: 1920x1080, fp16, one proces |
| R006 | 56.34 | ms | max | frame_time | measured | /tmp/opencode/compact2x_1080p_static.plan: 1920x1080, fp16, one proces |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/engine-int8.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 70.85 | ms | median | frame_time | measured | /tmp/opencode/c2x_int8_fp16heads.plan: 1920x1080, fp16, one process, n |
| R002 | 71.17 | ms | max | frame_time | measured | /tmp/opencode/c2x_int8_fp16heads.plan: 1920x1080, fp16, one process, n |
| R003 | 0.0097 | % | single | share | measured | heldout_f100.raw: compact2x_1080p_int8.plan vs compact2x_1080p_static. |
| R004 | 18.87 | levels | max | peak | measured | heldout_f100.raw: compact2x_1080p_int8.plan vs compact2x_1080p_static. |
| R005 | 44.36 | dB | single | quality | measured | heldout_f100.raw: compact2x_1080p_int8.plan vs compact2x_1080p_static. |
| R006 | 0.2908 | % | single | share | measured | heldout_f100.raw: compact2x_1080p_int8_p9999.plan vs compact2x_1080p_s |
| R007 | 65.11 | levels | max | peak | measured | heldout_f100.raw: compact2x_1080p_int8_p9999.plan vs compact2x_1080p_s |
| R008 | 47.72 | dB | single | quality | measured | heldout_f100.raw: compact2x_1080p_int8_p9999.plan vs compact2x_1080p_s |
| R009 | 4.3885 | % | single | share | measured | heldout_f100.raw: c2x_int8_fp16heads.plan vs compact2x_1080p_static.pl |
| R010 | 89.48 | levels | max | peak | measured | heldout_f100.raw: c2x_int8_fp16heads.plan vs compact2x_1080p_static.pl |
| R011 | 37.95 | dB | single | quality | measured | heldout_f100.raw: c2x_int8_fp16heads.plan vs compact2x_1080p_static.pl |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/fast-preset.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| F001 | 78.22 | ms | median | frame_time | measured | BD Violet first 494 frames, model realesr-animevideov3(1).pth (a SECON |
| F002 | 63.66 | ms | median | frame_time | measured | BD Violet first 494 frames, model realesr-animevideov3(1).pth (a SECON |
| F003 | 0.01599 | % | max | share | measured | BD Violet first 494 frames, model realesr-animevideov3(1).pth (a SECON |
| R001 | 1.22872 | x | median |  | derived | BD Violet first 494 frames, model realesr-animevideov3(1).pth (a SECON |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/flip-condition.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.07345 | % | worst_of | share | measured | the 480 frames of Violet 20 s, luma gate against ungated |
| R002 | 49 | levels | max | peak | measured | frame 371, the worst-peak frame under luma |
| R003 | 149 | levels | max | peak | measured | frame 330, the worst-peak frame under channel-max |
| R004 | 37.27 | levels | max | block_mean | measured | frame 330, the worst-peak frame under channel-max |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/fp16-engine.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| FE001 | 78.328 | ms | mean |  | measured | every layer of the default-opt fp16 build |
| FE002 | 35.468 | ms | mean |  | measured | the seventeen PReLU layers, default-opt build |
| FE003 | 37.483 | ms | mean |  | measured | the sixteen body convolutions, default-opt build |
| FE004 | 1.233 | ms | mean |  | measured | layout copies and reformats, default-opt build |
| FE005 | 60 | count | single |  | measured | every layer of the default-opt fp16 build |
| FE006 | 47.503 | ms | mean |  | measured | every layer of the opt-5 fp16 build |
| FE007 | 40.577 | ms | mean |  | measured | the sixteen hop kernels (conv+bias+PReLU+select fused) |
| FE008 | 2.193 | ms | mean |  | measured | the first body conv at its own shape (head side) |
| FE009 | 1.625 | ms | mean |  | measured | the tail conv 64 -> 12 |
| FE010 | 1.104 | ms | mean |  | measured | the head conv 3 -> 64 |
| FE011 | 0.92 | ms | mean |  | measured | pixel shuffle + residual add |
| FE012 | 0.692 | ms | mean |  | measured | layout copies and reformats, opt-5 build |
| FE013 | 0.301 | ms | mean |  | measured | nearest-neighbour upsample of the LR input |
| FE014 | 0.548 | ms | mean |  | measured | the one reformat whose name mentions PRelu |
| FE015 | 25 | count | single |  | measured | every layer of the opt-5 fp16 build |
| FE016 | 280.72 | s | single |  | measured | the opt-5 build of this engine |
| FE017 | 132.955 | s | single |  | measured | the default-opt build of this engine |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/frame-pack-queue.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| E201 | 27.617 | s | single |  | measured | a full 495-frame export to HEVC on the hardware encoder |
| E202 | 25.018 | s | single |  | measured | a full 495-frame export to HEVC on the hardware encoder |
| E203 | 35.88 | ms | single |  | measured | a full 495-frame export to HEVC on the hardware encoder |
| E204 | 34.72 | ms | single |  | measured | a full 495-frame export to HEVC on the hardware encoder |
| PQ001 | 2.0959 | ms | median |  | measured | one 4K yuv420p payload (3840x2160, 12,441,600 B) copied from a contigu |
| PQ002 | 1.9007 | ms | median |  | measured | one 4K yuv420p payload (3840x2160, 12,441,600 B) copied from a contigu |
| PQ003 | 2.7708 | ms | median |  | measured | one 4K yuv420p payload (3840x2160, 12,441,600 B) copied from a contigu |
| PQ004 | 2.8013 | ms | median |  | measured | one 4K yuv420p payload (3840x2160, 12,441,600 B) copied from a contigu |
| PQ005 | 2.1611 | ms | median |  | measured | one 4K yuv420p payload (3840x2160, 12,441,600 B) copied from a contigu |
| PQ006 | 1.9066 | ms | median |  | measured | one 4K yuv420p payload (3840x2160, 12,441,600 B) copied from a contigu |
| PQ007 | 38.565 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ008 | 33.775 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ009 | 3.76 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ010 | 0.38 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ011 | 3.7 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ012 | 0.275 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ013 | 0.06 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ014 | 0.1 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ015 | 33.57 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ016 | 33.145 | ms | median |  | measured | bd_violet20s.mkv, 495 frames rendered to the null sink, int8 fit, no t |
| PQ017 | 0 | count | single |  | measured | a 4 s 4K fixture (gapped): 102 decoded output frames per arm |
| PQ018 | 0 | count | single |  | measured | a 4 s 4K fixture (gapless): 96 decoded output frames per arm |
| PQ019 | 0 | count | single |  | measured | a 4 s 4K fixture (10bit): 96 decoded output frames per arm |
| PQ020 | 0 | count | single |  | measured | a 4 s 4K fixture (treuse): 96 decoded output frames per arm |
| PQ021 | 0 | count | single |  | measured | a 4 s 4K fixture (tile): 96 decoded output frames per arm |
| PQ022 | 0 | count | single |  | measured | a 4 s 4K fixture (hdr): 96 decoded output frames per arm |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/frame-pipeline.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| F001 | 33.52 | ms | median | loop | measured | bd_violet20s.mkv, 494 frames, null sink, the payload copy moved to its |
| F002 | 4.36 | ms | median | pack | measured | bd_violet20s.mkv, 494 frames, null sink, the payload copy moved to its |
| F003 | 33.55 | ms | median | loop | measured | bd_violet20s.mkv, 494 frames, null sink, the payload copy moved to its |
| F004 | 4.36 | ms | median | pack | measured | bd_violet20s.mkv, 494 frames, null sink, the payload copy moved to its |
| F005 | 33.54 | ms | median | loop | measured | bd_violet20s.mkv, 494 frames, null sink, an event guard before the wri |
| F006 | 4.36 | ms | median | pack | measured | bd_violet20s.mkv, 494 frames, null sink, an event guard before the wri |
| F007 | 33.53 | ms | median | loop | measured | bd_violet20s.mkv, 494 frames, null sink, an event guard before the wri |
| F008 | 4.36 | ms | median | pack | measured | bd_violet20s.mkv, 494 frames, null sink, an event guard before the wri |
| PG001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, payload read without an event  |
| PG002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, payload read without an event  |
| PG003 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, payload read without an event  |
| PG004 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, payload read without an event  |
| R001 | 0.03 | ms | median |  | derived | bd_violet20s.mkv, 494 frames, null sink, the payload copy moved to its |
| R002 | 0 | ms | median |  | derived | bd_violet20s.mkv, 494 frames, null sink, the payload copy moved to its |
| R003 | -0.01 | ms | median |  | derived | bd_violet20s.mkv, 494 frames, null sink, an event guard before the wri |
| R004 | 0 | ms | median |  | derived | bd_violet20s.mkv, 494 frames, null sink, an event guard before the wri |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/frame-upload.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PA01 | 1.42 | ms | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse, ring o |
| PA02 | 0.01 | ms | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse, ring o |
| UP01 | 1.0177 | ms | median |  | measured | one input frame: 1920x1080 rgb24 bytes -> the model's (1,3,H,W) fp16 t |
| UP02 | 0.9708 | ms | median |  | measured | one input frame: 1920x1080 rgb24 bytes -> the model's (1,3,H,W) fp16 t |
| UP03 | 0.7502 | ms | median |  | measured | one input frame: 1920x1080 rgb24 bytes -> the model's (1,3,H,W) fp16 t |
| UP04 | 0.086 | ms | median |  | measured | one input frame: 1920x1080 rgb24 bytes -> the model's (1,3,H,W) fp16 t |
| UP05 | 35.83 | ms | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse, pack r |
| UP06 | 33.84 | ms | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse, pack r |
| UP07 | 2.34 | ms | median |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse, pack r |
| UP08 | 0.13 | ms | median |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse, pack r |
| UP09 | 35.8 | ms | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse, pack r |
| UP10 | 34.48 | ms | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse, pack r |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/gate-action-scenes.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 22.58 | levels | single | noise_floor | measured | 20 s from 19:40 of Chainsaw Man ep01 (the battle scene), gated vs unga |
| R002 | 0 | % | worst_of | share | measured | 20 s from 19:40 of Chainsaw Man ep01 (the battle scene), gated vs unga |
| R003 | 36.73 | levels | single | noise_floor | measured | 20 s from 14:23 of Violet Evergarden ep01, gated vs ungated |
| R004 | 0 | % | worst_of | share | measured | 20 s from 14:23 of Violet Evergarden ep01, gated vs ungated |
| R005 | 481 | frames | sum | count | measured | the 481 frames of the 20 s Chainsaw clip, compared twice by two instru |
| R006 | 4.3 | x | single | speedup | measured | the 481 frames of the 20 s Chainsaw clip, compared twice by two instru |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/gate-bd.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| F1001 | 1.67 | levels | single |  | measured | the first 16 rendered frames (the tuner's window) |
| F1002 | 0.082 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F1003 | 0.266 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F1004 | 25 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F2001 | 22.58 | levels | single |  | measured | the first 16 rendered frames (the tuner's window) |
| F2002 | 0.01 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F2003 | 0.01 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F2004 | 19 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F3001 | 1 | levels | single |  | measured | the first 16 rendered frames (the tuner's window) |
| F3002 | 25.6 | % | single |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F3003 | 0.004 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F3004 | 0.011 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F3005 | 24 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F4001 | 1.23 | levels | single |  | measured | the first 16 rendered frames (the tuner's window) |
| F4002 | 69.8 | % | single |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F4003 | 0.082 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F4004 | 0.139 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F4005 | 38 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F5001 | 0.66 | levels | single |  | measured | the first 16 rendered frames (the tuner's window) |
| F5002 | 20.8 | % | single |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F5003 | 0.001 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F5004 | 0.001 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F5005 | 11 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F6001 | 67.8 | % | single |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F6002 | 0.082 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F6003 | 0.266 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F6004 | 25 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F7001 | 67.8 | % | single |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F7002 | 0.688 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F7003 | 0.918 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F7004 | 68 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F8001 | 0.688 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F8002 | 0.918 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F8003 | 68 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F9001 | 0.004 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F9002 | 0.015 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| F9003 | 25 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| V1001 | 60.15 | ms | mean |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V1002 | 0.082 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V1003 | 0.266 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V1004 | 25 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V2001 | 52.6 | ms | mean |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V2002 | 0.688 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V2003 | 0.918 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V2004 | 68 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V3001 | 59.42 | ms | mean |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V3002 | 0.004 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V3003 | 0.011 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V3004 | 24 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V4001 | 1 | levels | single |  | measured | the first 16 rendered frames (the tuner's window) |
| V4002 | 25.6 | % | single |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V4003 | 47.94 | ms | mean |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V4004 | 0.004 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V4005 | 0.011 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V4006 | 24 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V5001 | 62.42 | ms | mean |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V5002 | 0.004 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V5003 | 0.015 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| V5004 | 25 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18, output null |
| W1001 | 0.082 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W1002 | 0.266 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W1003 | 25 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W2001 | 0.688 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W2002 | 0.918 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W2003 | 68 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W3001 | 0.004 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W3002 | 0.011 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W3003 | 24 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W4001 | 1 | levels | single |  | measured | the first 16 rendered frames (the tuner's window) |
| W4002 | 25.6 | % | single |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W4003 | 0.004 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W4004 | 0.011 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W4005 | 24 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W5001 | 0.004 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W5002 | 0.015 | % | worst_of |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |
| W5003 | 25 | levels | max |  | measured | BD 1080p24 stream copy, 2026-11-18 re-measurement |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/gate-channel-max-calm.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.02932 | % | worst_of | share | measured | the 249 frames of the calm 8 s Chainsaw cut, channel-max gate (chain 2 |
| R002 | 22 | levels | max | peak | measured | the 249 frames of the calm 8 s Chainsaw cut, channel-max gate (chain 2 |
| R003 | 0.04989 | % | worst_of | share | measured | the 250 frames of the calm 8 s Violet cut, channel-max gate (chain 2)  |
| R004 | 0.08769 | % | worst_of | share | measured | the same cut at chain 3 - a different configuration, not a comparison |
| R005 | 73 | % | single | reuse | measured | a 120-frame cut of Chainsaw 20 s used for the tuner fail-open test |
| R006 | 63.9 | % | single | reuse | measured | a 120-frame cut of Chainsaw 20 s used for the tuner fail-open test |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/gate-channel-max-product.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.07546 | % | worst_of | share | measured | the 481 frames of Chainsaw Man 20 s, channel-max gate at 0.07% vs unga |
| R002 | 0 | frames | sum | count | measured | the 481 frames of Chainsaw Man 20 s, channel-max gate at 0.07% vs unga |
| R003 | 17.3 | % | single | reuse | measured | the 481 frames of Chainsaw Man 20 s, channel-max gate at 0.07% vs unga |
| R004 | 0.003412 | % | worst_of | share | measured | the 3 depth-2 pairs the channel-max gate would reuse at 32 triples |
| R005 | 0 | count | sum | count | measured | the 3 depth-2 pairs the channel-max gate would reuse at 32 triples |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/gate-channel-max.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 1 | x | single |  | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R002 | 0.993 | x | single |  | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R003 | 1 | count | single |  | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R004 | 17 | % | single | reuse | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R005 | 11.2 | levels | mean | levels | measured | frame 164, worst by HR share |
| R006 | 0.217737 | % | worst_of | share | measured | the depth-2 pair that survives every threshold |
| R007 | 0.0755 | % | worst_of | share | measured | the 82 reused frames whose HR share stays under the 0.1% bar |
| R008 | 2.04 | x | median | factor | measured | the 100 frames the shipped gate reused |
| R009 | 9.5 | x | p90 | factor | measured | the 100 frames the shipped gate reused |
| R010 | 3 | levels | max | levels | measured | one 1920x1080 frame |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/gate-decision-vs-acceptance.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 3.294 | levels | single | block_mean | measured | frame 164 of Chainsaw Man 20 s, the worst gated frame |
| R002 | 0.49372 | % | single | share | measured | frame 164 of Chainsaw Man 20 s, the worst gated frame |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/gate-default-vs-ungated.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.49372 | % | worst_of | share | measured | the 481 frames of the gated fp16 render of Chainsaw Man 20 s, 1920x108 |
| R002 | 18 | frames | sum | count | measured | the 481 frames of the gated fp16 render of Chainsaw Man 20 s, 1920x108 |
| R003 | 0 | % | worst_of | share | measured | the 481 frames of the gated fp16 render of Chainsaw Man 20 s, 1920x108 |
| R004 | 14 | levels | max | peak | measured | the 481 frames of the gated fp16 render of Chainsaw Man 20 s, 1920x108 |
| R005 | 3.91 | levels | max | block_mean | measured | the 481 frames of the gated fp16 render of Chainsaw Man 20 s, 1920x108 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/gate-roc.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.989 | x | single |  | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R002 | 0.993 | x | single |  | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R003 | 0.507 | x | single |  | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R004 | 82 | frames | sum | count | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R005 | 18 | frames | sum | count | measured | the 100 frames the shipped gate reused on Chainsaw Man 20 s |
| R006 | 252 | levels | median | levels | measured | frame 164, the worst by share |
| R007 | 50 | levels | median | levels | measured | frame 432, the worst by peak |
| R008 | 4 | levels | max | peak | measured | one 1080p frame through the model |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/hook-cost.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 879.7 | ms | mean | time | measured | one 1920x1080 frame through the model |
| R002 | 158 | ms | mean | time | measured | one 1920x1080 frame through the model |
| R003 | 889.4 | ms | mean | time | measured | one 1920x1080 frame through the model |
| R004 | 2.2 | ms | mean | time | measured | one 1920x1080 frame through the model |
| R005 | 13.27 | ms | single | time | measured | one 1920x1080 frame through the model |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/input-path.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| I001 | 1.377 | ms | median |  | measured | 1920x1080 yuv420p10le payload, arm conv |
| I002 | 1.398 | ms | median |  | measured | 1920x1080 yuv420p10le payload, arm conv+clone |
| I003 | 1.252 | ms | median |  | measured | 1920x1080 yuv420p10le payload, arm conv-nosync |
| I004 | 1.306 | ms | median |  | measured | 1920x1080 yuv420p10le payload, arm nosync+clone |
| I005 | 0.11 | ms | median |  | measured | 1920x1080 yuv420p10le payload, arm clone-only |
| R001 | 0.125 | ms | median |  | derived | 1920x1080 yuv420p10le payload, arm conv |
| R002 | 0.021 | ms | median |  | derived | 1920x1080 yuv420p10le payload, arm conv+clone |
| R003 | -0.071 | ms | median |  | derived | 1920x1080 yuv420p10le payload, arm nosync+clone |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/luma-cell-block-mean.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 3.78 | levels | max | block_mean | measured | all 480 frames of Violet 20 s, gated against ungated, same comparator |
| R002 | 37.27 | levels | max | block_mean | measured | all 480 frames of Violet 20 s, gated against ungated, same comparator |
| R003 | 5.32 | levels | max | block_mean | measured | all 480 frames of Violet 20 s, gated against ungated, same comparator |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/payload-guard-pair.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PG001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, payload read without an event  |
| PG002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, payload read without an event  |
| PG003 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, payload read without an event  |
| PG004 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, payload read without an event  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/pipe-ab.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| ID001 | 0 | % | worst_of | share | measured | identity control: one file on both sides, 495 frames |
| ID002 | 0 | count | single | pixel_defect | measured | identity control: one file on both sides, 495 frames |
| ID003 | 0 | levels | max | excess | measured | identity control: one file on both sides, 495 frames |
| ID004 | 0 | levels | max | peak | measured | identity control: one file on both sides, 495 frames |
| PA001 | 0 | % | worst_of | share | measured | rgb48 arm twice, 495 frames |
| PA002 | 0 | count | single | pixel_defect | measured | rgb48 arm twice, 495 frames |
| PA003 | 0 | levels | max | excess | measured | rgb48 arm twice, 495 frames |
| PA004 | 0 | levels | max | peak | measured | rgb48 arm twice, 495 frames |
| PB001 | 0 | % | worst_of | share | measured | yuv420p10 arm twice, 495 frames |
| PB002 | 0 | count | single | pixel_defect | measured | yuv420p10 arm twice, 495 frames |
| PB003 | 0 | levels | max | excess | measured | yuv420p10 arm twice, 495 frames |
| PB004 | 0 | levels | max | peak | measured | yuv420p10 arm twice, 495 frames |
| PC001 | 1.1794 | % | worst_of | share | measured | 495 frames of the 20.6 s clip at 2880x2160, HEVC 10-bit: rgb48le arm v |
| PC002 | 126 | count | single | pixel_defect | measured | 495 frames of the 20.6 s clip at 2880x2160, HEVC 10-bit: rgb48le arm v |
| PC003 | 5.5166 | levels | max | excess | measured | 495 frames of the 20.6 s clip at 2880x2160, HEVC 10-bit: rgb48le arm v |
| PC004 | 84 | levels | max | peak | measured | 495 frames of the 20.6 s clip at 2880x2160, HEVC 10-bit: rgb48le arm v |
| PL001 | 3.21502e-05 | % | worst_of | share | measured | 24 frames spread over the 20.6 s clip (0-0.25, 6-6.25, 12-12.25, 18-18 |
| PL002 | 0 | count | single | pixel_defect | measured | 24 frames spread over the 20.6 s clip (0-0.25, 6-6.25, 12-12.25, 18-18 |
| PL003 | 1.98608 | levels | max | excess | measured | 24 frames spread over the 20.6 s clip (0-0.25, 6-6.25, 12-12.25, 18-18 |
| PL004 | 11 | levels | max | peak | measured | 24 frames spread over the 20.6 s clip (0-0.25, 6-6.25, 12-12.25, 18-18 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/prelu-forms.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 23.51 | ms | median | frame_time | measured | C=32 prelu: whole 16-block body, 1920x1080, synthesized random weights |
| R002 | 25.06 | ms | median | frame_time | measured | C=32 affine: whole 16-block body, 1920x1080, synthesized random weight |
| R003 | 26.89 | ms | median | frame_time | measured | C=32 leaky: whole 16-block body, 1920x1080, synthesized random weights |
| R004 | 46.8 | ms | median | frame_time | measured | C=64 prelu: whole 16-block body, 1920x1080, synthesized random weights |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/preview-cost.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PV001 | 0.18 | ms | mean |  | measured | the 118 frames of the run; a frame with no thumbnail reads 0 |
| PV002 | 0.41 | ms | median |  | measured | the 41 thumbnails the fast arm published in that run |
| PV003 | 2.83 | ms | max |  | measured | the 41 thumbnails the fast arm published in that run |
| PV004 | 0.28 | ms | mean |  | measured | the 118 frames of the run; a frame with no thumbnail reads 0 |
| PV005 | 0.49 | ms | median |  | measured | the 65 thumbnails the best arm published in that run |
| PV006 | 1.84 | ms | max |  | measured | the 65 thumbnails the best arm published in that run |
| PV007 | 16.46 | ms | median |  | measured | 8 timed calls of each implementation on one 4K frame |
| PV008 | 0.2 | ms | median |  | measured | 8 timed calls of each implementation on one 4K frame |
| PV009 | 24 | ms | max |  | measured | 60 timed rgb_planes calls on one 4K fp16 frame |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/preview-minify.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PM-BILINEAR-PHASE | 132 | levels | max |  | measured | bilinear arm, fit vs fit*1.0005 |
| PM-BILINEAR-PSNR | 12.73 | dB | single |  | measured | bilinear arm, fit view |
| PM-BILINEAR-SSIM | 45.11 | % | single |  | measured | bilinear arm, fit view |
| PM-MIPS-PHASE | 31 | levels | max |  | measured | mips arm, fit vs fit*1.0005 |
| PM-MIPS-PSNR | 23.55 | dB | single |  | measured | mips arm, fit view |
| PM-MIPS-SSIM | 92.31 | % | single |  | measured | mips arm, fit view |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/probe-adversarial.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.11 | % | worst_of | share | measured | the 13 worst reuse events of Chainsaw 20 s, ranked by the gate's chann |
| R002 | 0.083 | % | worst_of | share | measured | the 13 worst reuse events of Chainsaw 20 s, ranked by the gate's chann |
| R003 | 0 | % | worst_of | share | measured | the 4 depth-1 pairs of the 16-triple spread sample |
| R004 | 0.168 | % | worst_of | share | measured | the 13 worst reuse events of Violet 20 s, chain 4 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/probe-cost.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 2.88 | s | single | time | measured | one clip, 16 decoded triples, 1920x1080 -> 2160p |
| R002 | 21.14 | s | single | time | measured | one clip, 16 decoded triples, 1920x1080 -> 2160p |
| R003 | 19.06 | s | single | time | measured | one clip, 16 decoded triples, 1920x1080 -> 2160p |
| R004 | 1.93 | s | single | time | measured | one clip, 16 decoded triples, 1920x1080 -> 2160p |
| R005 | 45.14 | s | sum | time | measured | one clip, 16 decoded triples, 1920x1080 -> 2160p |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/probe-mirror-and-blockmax.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.095 | % | worst_of | share | measured | the 8 test pairs of Violet at 16 triples, mirrored order |
| R002 | 0.077 | % | worst_of | share | measured | the 8 test pairs of Violet at 16 triples, mirrored order |
| R003 | 0.07108 | % | single | share | measured | frame 475 against its closest earlier frame |
| R004 | 17.3 | % | single | reuse | measured | the 481 frames of Chainsaw 20 s with the block-max condition at 8 |
| R005 | 0 | count | sum | count | measured | the 8 test pairs of Violet at 16 triples, mirrored order |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/probe-owner-and-scan-cost.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.08876 | % | single | share | measured | frame 441, the int8 worst |
| R002 | 0.07489 | % | single | share | measured | frame 441, the int8 worst |
| R003 | 0.00034 | % | worst_of | share | measured | the 481 frames of Chainsaw 20 s under int8 and the channel-max gate |
| R004 | 11.46 | s | single | time | measured | the 481 frames of Chainsaw 20 s under int8 and the channel-max gate |
| R005 | 1.7 | x | single | factor | measured | the product probe's 7 depth-2 pairs on Violet |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/probe-owner-split-and-band.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 24 | levels | max | peak | measured | one 4K frame of the ungated Violet render |
| R002 | 0.12727 | % | worst_of | share | measured | the 480 frames of Violet 20 s under int8 and the channel-max gate |
| R003 | 0.08738 | % | worst_of | share | measured | the 480 frames of Violet 20 s under int8 and the channel-max gate |
| R004 | 1 | frames | sum | count | measured | the 481 frames of Chainsaw 20 s under the channel-max gate |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/probe-threshold-invariance.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.217737 | % | worst_of | share | measured | the 2 depth-2 pairs the gate would reuse at threshold 4.0 or 5.0 |
| R002 | 0.217737 | % | worst_of | share | measured | the 1 depth-2 pair left when the gate's threshold is 3.0 |
| R003 | 0.16745 | % | worst_of | share | measured | the 6 depth-2 pairs the gate would reuse on Violet at 16 triples |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/product-probe-engine.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.001 | % | worst_of | share | measured | the product probe's 4 depth-1 pairs on Chainsaw, engine reference |
| R002 | 0.139 | % | worst_of | share | measured | the product probe's 7 depth-2 pairs on Violet, engine reference |
| R003 | 0.216 | % | worst_of | share | measured | the product probe's 7 depth-2 pairs on Violet, engine reference |
| R004 | 0.082 | % | worst_of | share | measured | the product probe's 7 depth-2 pairs on Violet, engine reference |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/pyramid-budget.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 7.5 | MB | single | reuse_buffer_total | assumed | 1920x1080, 64 ch fp16, 2-row reuse buffer per layer boundary |
| R002 | 29.5 | ms | single | dram_time_at_zero_absorption | assumed | 1920x1080, 64 ch fp16, 2-row reuse buffer per layer boundary |
| R003 | 33.1 | ms | single | compute_floor_fp16 | assumed | 1920x1080, 64 ch fp16, 2-row reuse buffer per layer boundary |
| R004 | 56.8 | ms | median | frame_time | assumed | 1920x1080, 64 ch fp16, 2-row reuse buffer per layer boundary |
| R005 | 1.71601 | x | single | ceiling_vs_measured | derived | 1920x1080, 64 ch fp16, 2-row reuse buffer per layer boundary |
| R006 | 15 | MB | single | reuse_buffer_total | assumed | 3840x2160, 64 ch fp16, 2-row reuse buffer per layer boundary |
| R007 | 118 | ms | single | dram_time_at_zero_absorption | assumed | 3840x2160, 64 ch fp16, 2-row reuse buffer per layer boundary |
| R008 | 132.2 | ms | single | compute_floor_fp16 | assumed | 3840x2160, 64 ch fp16, 2-row reuse buffer per layer boundary |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/ratio-floor-payload-and-peak.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.0215 | pp | median | delta | measured | the 67 Violet reuses whose fp16 share is at least 0.01% |
| R002 | 0.01387 | pp | single | delta | measured | frame 441 on Chainsaw |
| R003 | 24.9 | MB | single | bytes | measured | the 481 frames of Chainsaw 20 s at a null output |
| R004 | 128 | levels | max | peak | measured | the 67 Violet reuses whose fp16 share is at least 0.01% |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/residual-scale-ve.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.561807 | levels | median | levels | measured | ve60.raw 1920x1080, correction |out-nearest| |
| R002 | 1.88003 | levels | p90 | levels | measured | ve60.raw 1920x1080, correction |out-nearest| |
| R003 | 4.35137 | levels | p99 | levels | measured | ve60.raw 1920x1080, correction |out-nearest| |
| R004 | 8.24693 | levels | p99.9 | levels | measured | ve60.raw 1920x1080, correction |out-nearest| |
| R005 | 33.3861 | levels | max | levels | measured | ve60.raw 1920x1080, correction |out-nearest| |
| R006 | 99.8865 | % | single | levels | measured | ve60.raw 1920x1080, correction |out-nearest| |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/residual-scale.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 1.16189 | levels | median | levels | measured | frame1080p.raw 1440x1080, correction |out-nearest| |
| R002 | 4.82577 | levels | p90 | levels | measured | frame1080p.raw 1440x1080, correction |out-nearest| |
| R003 | 14.3499 | levels | p99 | levels | measured | frame1080p.raw 1440x1080, correction |out-nearest| |
| R004 | 44.6719 | levels | p99.9 | levels | measured | frame1080p.raw 1440x1080, correction |out-nearest| |
| R005 | 109.031 | levels | max | levels | measured | frame1080p.raw 1440x1080, correction |out-nearest| |
| R006 | 96.5152 | % | single | levels | measured | frame1080p.raw 1440x1080, correction |out-nearest| |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/reuse-decision-statistic.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| RU001 | 0.844 | AUC | single | ranking | measured | the 130 frames the auto gate reused in the 205-frame cut at 1040 s of  |
| RU002 | 0.723 | AUC | single | ranking | measured | the 130 frames the auto gate reused in the 205-frame cut at 1040 s of  |
| RU003 | 0.855 | AUC | single | ranking | measured | the 130 frames the auto gate reused in the 205-frame cut at 1040 s of  |
| RU004 | 0.906 | AUC | single | ranking | measured | the 130 frames the auto gate reused in the 205-frame cut at 1040 s of  |
| RU005 | 0.384 | AUC | single | ranking | measured | the 130 frames the auto gate reused in the 205-frame cut at 1040 s of  |
| RU006 | 91.5 | % | single | temporal texture | measured | the 130 reused frames of the 205-frame provable cut at 1040 s, plus th |
| RU007 | 1.026 | x | median | temporal texture | measured | the 74 frames the gate rendered (not reused) in the same run |
| RU008 | 0 | % | single | temporal texture | measured | the 74 frames the gate rendered (not reused) in the same run |
| RU009 | 88.2 | % | single | temporal texture | measured | the 93 reused frames whose worst-frame share is UNDER the 0.1% bar - t |
| RU010 | 0.994 | AUC | single | ranking | measured | the reused frames of the provable 960 s cut that the statistics were c |
| RU011 | 0.489 | AUC | single | ranking | measured | the reused frames of the provable 960 s cut that the statistics were c |
| RU012 | 0.991 | AUC | single | ranking | measured | the frames the gate reused in the provable cut at 1040s |
| RU013 | 0.988 | AUC | single | ranking | measured | the frames the gate reused in the provable cut at 960s |
| RU014 | 0.488 | AUC | single | ranking | measured | the frames the gate reused in the provable cut at 960s |
| RU017 | 0.09329 | % | worst_of | picture | measured | the frames the gate reused in the provable cut at chainsaw-1040s |
| RU018 | 0.388 | x | median | picture | measured | the frames the gate reused in the provable cut at chainsaw-1040s |
| RU019 | 0.775 | x | median | picture | measured | the frames the gate reused in the provable cut at chainsaw-1040s |
| RU020 | 1 | x | median | picture | measured | the frames the gate reused in the provable cut at chainsaw-1040s |
| RU021 | 0.79771 | % | worst_of | picture | measured | the frames the gate reused in the provable cut at chainsaw-1040s-clean |
| RU022 | 0.9738 | x | median | picture | measured | the frames the gate reused in the provable cut at chainsaw-1040s-clean |
| RU023 | 28.46 | % | single | violation rate | measured | the frames the gate reused in the provable cut, chainsaw-1040s |
| RU024 | 4.88 | % | single | violation rate | measured | the frames the gate reused in the provable cut, chainsaw-960s |
| RU025 | 0.344 | % | worst_of | picture | measured | the 130 frames the gate reused in the provable 1040 s cut, corrected t |
| RU026 | 0.838 | x | median | picture | measured | the 130 frames the gate reused in the provable 1040 s cut, corrected t |
| RU027 | 0.776 | AUC | single | ranking | measured | the reusable frames the DAG predictor was scored on, chainsaw-1040s |
| RU028 | 0.18 | AUC | single | ranking | measured | the reusable frames the DAG predictor was scored on, chainsaw-960s |
| RU029 | 1.001 | x | median | temporal texture | measured | the reused frames of the provable cut at chainsaw-1040s |
| RU030 | 1.02 | x | median | temporal texture | measured | the reused frames of the provable cut at chainsaw-960s |
| RU031 | 0.4916 | % | worst_of | picture | measured | the 130 frames the gate reused in the provable 1040 s cut, composed co |
| RU032 | 2.428 | ms | mean | frame_time | measured | 50 iterations of the split correction alone, after 10 warm-up, one pro |
| RU033 | 3 | count | single | acceptance | measured | the reused frames of the provable cut at chainsaw-960s |
| RU034 | 0.997 | x | median | picture | measured | the reused frames of the provable cut at chainsaw-1040s |
| RU035 | -15.6 | % | median | instrument | measured | the frame hops of the 1040 s cut that carry a coded motion field |
| RU049 | 26.01 | ms | median | instrument | measured | the 201 frames of the 960 s cut, rendered 1080p -> 4K through the app  |
| RU050 | 51.45 | ms | median | instrument | measured | the 201 frames of the 960 s cut, rendered 1080p -> 4K through the app  |
| RU051 | 0.1977 | % | max | instrument | measured | the 124 frames the product gate reuses on the 960 s cut, with the corr |
| RU052 | 40.26 | ms | median | instrument | measured | the 201 frames of the 960 s cut rendered by the product path |
| RU061 | 0.05626 | % | max |  | measured | the 41 frames of the w1040_x4 cut rendered by the 4x animevideov3 mode |
| RU062 | 0.05389 | % | max |  | measured | the 41 frames of the w1040_x4 cut rendered by the 4x animevideov3 mode |
| RU063 | 0 | % | median |  | measured | the 41 frames of the w1040_x4 cut rendered by the 4x animevideov3 mode |
| RU064 | 0.00407 | % | median |  | measured | the 41 frames of the w1040_x4 cut rendered by the 4x animevideov3 mode |
| RU065 | 40 | ms | median |  | measured | the 41 frames of the w1040_x4 cut rendered by the 4x animevideov3 mode |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/reuse-motion-content.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| RU044 | 3.1879 | % | max | instrument | measured | the 8 frames the gate reuses on the dense-motion cut (threshold forced |
| RU045 | 2.914 | % | max | instrument | measured | the 8 frames the gate reuses on the dense-motion cut (threshold forced |
| RU046 | 189 | levels | max | instrument | measured | the 8 frames the gate reuses on the dense-motion cut (threshold forced |
| RU047 | 8 | count | single | instrument | measured | the 8 frames the gate reuses on the dense-motion cut (threshold forced |
| RU048 | 31.16 | levels | single | instrument | measured | the 204 frames of the dense-motion cut |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/reuse-mv-reference.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| RU036 | 2.9 | % | median | instrument | measured | the P frames of the 960 s cut that carry a list0 motion field |
| RU037 | -8.1 | % | median | instrument | measured | the reused frames of the 960 s cut that sit over the 0.1% bar under th |
| RU038 | -13.45 | % | median | instrument | measured | the reused frames of the 960 s cut that sit over the 0.1% bar under th |
| RU039 | 3 | count | single | instrument | measured | the reused frames of the 960 s cut that sit over the 0.1% bar under th |
| RU040 | 14.32 | % | max | instrument | measured | consecutive frame pairs at the reused frames 1-56 of the 960 s cut, bo |
| RU041 | 3.2 | x | median | instrument | measured | the reused frames 9-24 of the 960 s cut, i.e. the segment where the bo |
| RU042 | 4 | count | single | instrument | measured | the reused frames of the 960 s cut, the same set the split correction  |
| RU043 | 4 | count | single | instrument | measured | the reused frames 15-60 of the 960 s cut, the window the upsampling pr |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/reuse-structural-gate.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| RV001 | 2.23 | levels | single |  | measured | the first 16 rendered frames (the tuner's window) |
| RV002 | 63.8 | % | single |  | measured | reuse structural gate |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/seek-e1-stage-attribution.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| E1-001 | 81.1 | ms | median |  | measured | two warm on-demand seeks of a 720p H.264 clip at 62.831 s |
| E1-002 | 14 | ms | median |  | measured | two warm on-demand seeks of a 720p H.264 clip at 62.831 s |
| E1-003 | 85 | % | median |  | measured | two warm on-demand seeks of a 720p H.264 clip at 62.831 s |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/shipped-cell-and-coverage.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.22 | % | worst_of | share | measured | the product probe's 8 test pairs on Chainsaw under the default luma ga |
| R002 | 0.06887 | % | single | share | measured | frame 475 on Chainsaw |
| R003 | 146 | levels | max | peak | measured | the 480 frames of Violet 20 s under int8 and the channel-max gate |
| R004 | 4.8 | % | single | share | measured | the product probe's 8 test pairs on Chainsaw under the default luma ga |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/shot-cascade.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 76.5169 | % | worst_of | share | measured | 2x_ModernSpanimationV1.pth against 2x-Futsuu-Anime(1).pth, 1920x1080 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/sources-bd.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| S001 | 37.7153 | Mbps | single |  | measured | BDRemux 1080p24 h264 High, -c copy (2026-11-18) |
| S002 | 495 | count | single |  | measured | BDRemux 1080p24 h264 High, -c copy (2026-11-18) |
| S003 | 494 | count | single |  | measured | BDRemux 1080p24 h264 High, -c copy (2026-11-18) |
| S004 | 39.5525 | Mbps | single |  | measured | BDRemux 1080p24 h264 High, -c copy (2026-11-18) |
| S005 | 503 | count | single |  | measured | BDRemux 1080p24 h264 High, -c copy (2026-11-18) |
| S006 | 502 | count | single |  | measured | BDRemux 1080p24 h264 High, -c copy (2026-11-18) |
| S007 | 4.0383 | Mbps | single |  | measured | 4 Mbps h264 re-encode (labelled "BD" until 2026-11-18) |
| S008 | 480 | count | single |  | measured | 4 Mbps h264 re-encode (labelled "BD" until 2026-11-18) |
| S009 | 3.98243 | Mbps | single |  | measured | 4 Mbps h264 re-encode (labelled "BD" until 2026-11-18) |
| S010 | 480 | count | single |  | measured | 4 Mbps h264 re-encode (labelled "BD" until 2026-11-18) |
| S011 | 34.8281 | Mbps | single |  | measured | BDRemux 8 s cut, -c copy |
| S012 | 249 | count | single |  | measured | BDRemux 8 s cut, -c copy |
| S013 | 248 | count | single |  | measured | BDRemux 8 s cut, -c copy |
| S014 | 38.2028 | Mbps | single |  | measured | BDRemux 8 s cut, -c copy |
| S015 | 250 | count | single |  | measured | BDRemux 8 s cut, -c copy |
| S016 | 38.2571 | Mbps | single |  | measured | BDRemux action-scene cut, -c copy |
| S017 | 487 | count | single |  | measured | BDRemux action-scene cut, -c copy |
| S018 | 486 | count | single |  | measured | BDRemux action-scene cut, -c copy |
| S019 | 39.5525 | Mbps | single |  | measured | BDRemux battle-scene cut, -c copy (the same media as bd_csm20s.mkv) |
| S020 | 503 | count | single |  | measured | BDRemux battle-scene cut, -c copy (the same media as bd_csm20s.mkv) |
| S021 | 502 | count | single |  | measured | BDRemux battle-scene cut, -c copy (the same media as bd_csm20s.mkv) |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/splitter-stage-attribution.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| SPL-001 | 0.031 | ms | median |  | measured | two warm 60-step splitter drags (round 1 excluded) |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/startup-split.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| ST001 | 33.15 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| ST002 | 2.39 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| ST003 | 23.89 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| ST004 | 6.56 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/streams.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 1.001 | x | median | concurrency_ratio | measured | 2 independent contexts of one plan, 1920x1080, no encoder |
| R002 | 1.001 | x | median | concurrency_ratio | measured | 2 independent contexts of one plan, 1920x1080, no encoder |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/tenbit-pipe.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| TB001 | 1 | levels | max | yuv420p10le_roundtrip | measured | every legal 10-bit luma code, chroma neutral (synthetic, in gamut) |
| TB002 | 0 | levels | max | yuv420p10le_roundtrip | measured | every U code that keeps RGB in gamut at co-varied luma (synthetic) |
| TB003 | 1 | levels | max | yuv420p10le_roundtrip | measured | every V code that keeps RGB in gamut at co-varied luma (synthetic) |
| TB004 | 2 | levels | max | yuv420p10le_roundtrip | measured | native1440_20s.mkv, 5 frames spread over the clip (the app's own reade |
| TB005 | 1 | levels | max | yuv420p10le_roundtrip | measured | native1440_20s.mkv, 5 frames spread over the clip (the app's own reade |
| TB006 | 648 | count | single | yuv420p10le_roundtrip | measured | native1440_20s.mkv, 5 frames spread over the clip (the app's own reade |
| TB007 | 647 | count | single | yuv420p10le_roundtrip | measured | native1440_20s.mkv, 5 frames spread over the clip (the app's own reade |
| TB008 | 99.899 | % | max | yuv420p10le_roundtrip | measured | native1440_20s.mkv, 5 frames spread over the clip (the app's own reade |
| TB009 | 1.957 | % | max | yuv420p10le_roundtrip | measured | native1440_20s.mkv, 5 frames spread over the clip (the app's own reade |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/wsp/verified/records/wall-fixed-cost.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 45.02 | ms | mean | frame_time | measured | the 481 frames of Chainsaw 20 s, rendered to a null muxer |
| R002 | 50.33 | ms | mean | frame_time | measured | the 481 frames of Chainsaw 20 s, rendered to a null muxer |
| R003 | 1.118 | x | single | speedup | measured | the 481 frames of Chainsaw 20 s, rendered to a null muxer |
| R004 | 41 | frames | sum | count | measured | the 83 reuses the shipped channel-max gate makes, from the render's ow |
| R005 | 0.07546 | % | worst_of | share | measured | the 83 reuses the shipped channel-max gate makes, from the render's ow |
| R006 | 0.0116 | % | single | share | measured | one 1080p frame |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-1440x1080-native.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.03601 | % | worst_of | share | measured | native1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| R002 | 5.29 | s | single | frame_time | measured | native1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| R003 | 0.02826 | % | worst_of | share | measured | native1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| R004 | 0.46 | s | single | frame_time | measured | native1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-1440x1080.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| N001 | 0.03601 | % | worst_of | share | measured | native1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| N002 | 5.29 | s | single | frame_time | measured | native1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| N003 | 0.02826 | % | worst_of | share | measured | native1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| N004 | 0.46 | s | single | frame_time | measured | native1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| R001 | 0.01186 | % | worst_of | share | measured | violet1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| R002 | 5.24 | s | single | frame_time | measured | violet1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| R003 | 0.01347 | % | worst_of | share | measured | violet1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| R004 | 0.47 | s | single | frame_time | measured | violet1440.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16 mo |
| T001 | 4.68 | ms | single | frame_time | measured | violet1440.mkv, int8 body, reuse off, last 8 frames of one run |
| T002 | 1.17 | ms | single | frame_time | measured | violet1440.mkv, int8 body, reuse off, last 8 frames of one run |
| T003 | 1.97 | ms | single | frame_time | measured | violet1440.mkv, int8 body, reuse off, last 8 frames of one run |
| T004 | 0.9 | ms | single | frame_time | measured | violet1440.mkv, int8 body, reuse off, last 8 frames of one run |
| T005 | 0.64 | ms | single | frame_time | measured | violet1440.mkv, int8 body, reuse off, last 8 frames of one run |
| T006 | 4.7 | ms | single | frame_time | measured | violet1440.mkv, int8 body, reuse off, last 8 frames of one run |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-and-violet-sweeps.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.08876 | % | worst_of | share | measured | the 481 frames of Chainsaw Man 20 s, int8 body under the channel-max g |
| R002 | 0 | frames | sum | count | measured | the 481 frames of Chainsaw Man 20 s, int8 body under the channel-max g |
| R003 | 0.07345 | % | worst_of | share | measured | the 480 frames of Violet Evergarden 20 s, fp16 under the channel-max g |
| R004 | 0 | frames | sum | count | measured | the 480 frames of Violet Evergarden 20 s, fp16 under the channel-max g |
| R005 | 70.8 | % | single | reuse | measured | the 480 frames of Violet Evergarden 20 s, fp16 under the channel-max g |
| R006 | 6 | frames | sum | count | measured | the 78 reuses the channel-max gate makes in the simulation |
| R007 | 0.07489 | % | worst_of | share | measured | the 78 reuses the channel-max gate makes in the simulation |
| R008 | 0.00917 | % | worst_of | share | measured | the 78 reuses the channel-max gate makes in the simulation |
| R009 | 1.32 | x | median | factor | measured | the 2 reuses whose LR share falls in [0.04%, 0.10%] |
| R010 | 0.07108 | % | single | share | measured | the 78 reuses the channel-max gate makes in the simulation |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-beacon-scale.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| BK001 | 0 | % | single |  | measured | csm_10.rgb, policy K=2 |
| BK002 | 0.000161 | % | single |  | measured | violet_15.rgb, policy K=2 |
| BK003 | 0.000382 | % | single |  | measured | violet_5.rgb, policy K=2 |
| BK004 | 0 | % | single |  | measured | csm_10.rgb, policy K=3 |
| BK005 | 0.00092 | % | single |  | measured | violet_15.rgb, policy K=3 |
| BK006 | 0.002793 | % | single |  | measured | violet_5.rgb, policy K=3 |
| BK007 | 0 | % | single |  | measured | csm_10.rgb, policy K=4 |
| BK008 | 0.003533 | % | single |  | measured | violet_15.rgb, policy K=4 |
| BK009 | 0.003967 | % | single |  | measured | violet_5.rgb, policy K=4 |
| BK010 | 0 | % | single |  | measured | csm_10.rgb, policy fitted |
| BK011 | 0.623453 | % | single |  | measured | violet_15.rgb, policy fitted |
| BK012 | 0.476631 | % | single |  | measured | violet_5.rgb, policy fitted |
| BK013 | 31.2502 | % | max | saturation_fit | measured | the sixteen hops, frame violet_5.rgb |
| BK014 | 2.8101 | x | max | grid_ratio | measured | the sixteen hops, frame violet_5.rgb |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-block-probe.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 1.848 | ms | median | engine_time | measured | one 3x3 conv 64->64 NHWC int8 + per-channel PReLU + requant, 1920x1080 |
| R002 | 82.8 | TOPS | median | rate | measured | one 3x3 conv 64->64 NHWC int8 + per-channel PReLU + requant, 1920x1080 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-block.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 1.84 | ms | median | engine_time | measured | one 3x3 conv 64->64 NHWC int8 + per-channel PReLU + requant, 1920x1080 |
| R002 | 83.1 | TOPS | median | rate | measured | one 3x3 conv 64->64 NHWC int8 + per-channel PReLU + requant, 1920x1080 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-body-ve.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.0062 | % | single | share | measured | int8_ve_out.raw vs ref_ve_out.raw at 3840x2160 |
| R002 | 11.95 | levels | max | peak | measured | int8_ve_out.raw vs ref_ve_out.raw at 3840x2160 |
| R003 | 53.15 | dB | single | quality | measured | int8_ve_out.raw vs ref_ve_out.raw at 3840x2160 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-calib-crops.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| CC001 | 2.095 | s | single |  | measured | the same model, the same eight frames, two calibration populations |
| CC002 | 0.287 | s | single |  | measured | the same model, the same eight frames, two calibration populations |
| CC003 | 12.635 | s | single |  | measured | the same model, the same eight frames, two calibration populations |
| CC004 | 0.563 | s | single |  | measured | the same model, the same eight frames, two calibration populations |
| CC005 | 4.82253e-05 | % | worst_of | worst_share | measured | BD Violet, 494 frames, ffv1 lossless, crops against full-frame calibra |
| CC006 | 11 | levels | max | peak | measured | BD Violet, 494 frames, ffv1 lossless, crops against full-frame calibra |
| SC001 | 9.79 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| SC002 | 2.38 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| SC003 | 5.84 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| SC004 | 1.28 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-calib-fade.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| FD001 | 0.0377725 | % | worst_of |  | measured | Interstellar cut that opens on black, hybrid against spread |
| FD002 | 0.000349633 | % | worst_of |  | measured | BD Violet, hybrid against spread |
| FD003 | 4.13308 | % | worst_of |  | measured | Interstellar cut, pure sequential |
| FD004 | 6.05 | s | single |  | measured | one cold backend process, hybrid calibration |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-calib-seq.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| SQ001 | 4.662 | s | single |  | measured | bd_violet20s, 16 triples, 1920x1080, the probe's own decode path |
| SQ002 | 0.63 | s | single |  | measured | bd_violet20s, 16 triples, 1920x1080, the probe's own decode path |
| SQ003 | 0.000434028 | % | worst_of |  | measured | BD Violet, 494 frames, ffv1 lossless |
| SQ004 | 4.95 | s | single |  | measured | one cold backend process, both changes on |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-calibration-crops-spread.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.02159 | % | worst_of | share | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| R002 | 6.77 | s | single | frame_time | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| R003 | 0.02139 | % | worst_of | share | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| R004 | 0.42 | s | single | frame_time | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-calibration-crops.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.02256 | % | worst_of | share | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| R002 | 7.09 | s | single | frame_time | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| R003 | 0.01881 | % | worst_of | share | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| R004 | 0.45 | s | single | frame_time | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| S001 | 0.02159 | % | worst_of | share | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| S002 | 6.77 | s | single | frame_time | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| S003 | 0.02139 | % | worst_of | share | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |
| S004 | 0.42 | s | single | frame_time | measured | bd_violet20s.mkv, 1080p, test frames [29, 44, 274, 400], body vs fp16  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-calibration-ordering.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| A001 | 0.450497 | % | worst_of |  | measured | before the fix: certificate ON vs OFF |
| A002 | 356 | count | single |  | measured | before the fix: certificate ON vs OFF |
| A003 | 6.23486 | levels | max |  | measured | before the fix: certificate ON vs OFF |
| A004 | 60 | levels | max |  | measured | before the fix: certificate ON vs OFF |
| B001 | 0.00318287 | % | worst_of |  | measured | after the fix: certificate ON vs OFF |
| B002 | 0 | count | single |  | measured | after the fix: certificate ON vs OFF |
| B003 | 2.20581 | levels | max |  | measured | after the fix: certificate ON vs OFF |
| B004 | 25 | levels | max |  | measured | after the fix: certificate ON vs OFF |
| C001 | 0 | % | worst_of |  | measured | the fix itself: certificate OFF before vs after |
| C002 | 0 | count | single |  | measured | the fix itself: certificate OFF before vs after |
| C003 | 0 | levels | max |  | measured | the fix itself: certificate OFF before vs after |
| C004 | 0 | levels | max |  | measured | the fix itself: certificate OFF before vs after |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-certificate-removal.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| A001 | 0 | % | worst_of |  | measured | certificate ON vs pre-change tree 462bf94f |
| A002 | 0 | count | single |  | measured | certificate ON vs pre-change tree 462bf94f |
| A003 | 0 | levels | max |  | measured | certificate ON vs pre-change tree 462bf94f |
| A004 | 0 | levels | max |  | measured | certificate ON vs pre-change tree 462bf94f |
| B001 | 0.450497 | % | worst_of |  | measured | pre-change tree 462bf94f vs today, certificate OFF |
| B002 | 356 | count | single |  | measured | pre-change tree 462bf94f vs today, certificate OFF |
| B003 | 6.23486 | levels | max |  | measured | pre-change tree 462bf94f vs today, certificate OFF |
| B004 | 60 | levels | max |  | measured | pre-change tree 462bf94f vs today, certificate OFF |
| C001 | 0.450497 | % | worst_of |  | measured | today with the certificate ON vs today with it OFF |
| C002 | 356 | count | single |  | measured | today with the certificate ON vs today with it OFF |
| C003 | 6.23486 | levels | max |  | measured | today with the certificate ON vs today with it OFF |
| C004 | 60 | levels | max |  | measured | today with the certificate ON vs today with it OFF |
| D001 | 0 | % | worst_of |  | measured | A/A, same code twice |
| D002 | 0 | count | single |  | measured | A/A, same code twice |
| D003 | 0 | levels | max |  | measured | A/A, same code twice |
| D004 | 0 | levels | max |  | measured | A/A, same code twice |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-d2-control.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.217737 | % | worst_of | share | measured | csm20s.mkv, 2 gate-reused pairs, both steps of 8 test pairs, sample 16 |
| R002 | 0.191008 | % | worst_of | share | measured | csm20s.mkv, 2 gate-reused pairs, both steps of 8 test pairs, sample 16 |
| R003 | 7.2338e-05 | % | worst_of | share | measured | csm20s.mkv, 4 gate-reused pairs, one step of 8 test pairs, sample 16 t |
| R004 | 0 | % | worst_of | share | measured | csm20s.mkv, 4 gate-reused pairs, one step of 8 test pairs, sample 16 t |
| R005 | 0.000180845 | % | worst_of | share | measured | csm20s.mkv, 8 test pairs of 8 test pairs, sample 16 triples at 1920x10 |
| R006 | 0.16745 | % | worst_of | share | measured | violet20s.mkv, 6 gate-reused pairs, both steps of 8 test pairs, sample |
| R007 | 0.0769194 | % | worst_of | share | measured | violet20s.mkv, 6 gate-reused pairs, both steps of 8 test pairs, sample |
| R008 | 0.108133 | % | worst_of | share | measured | violet20s.mkv, 7 gate-reused pairs, one step of 8 test pairs, sample 1 |
| R009 | 0.0270544 | % | worst_of | share | measured | violet20s.mkv, 7 gate-reused pairs, one step of 8 test pairs, sample 1 |
| R010 | 0.0437645 | % | worst_of | share | measured | violet20s.mkv, 8 test pairs of 8 test pairs, sample 16 triples at 1920 |
| R011 | 0.160313 | % | worst_of | share | measured | csm20s.mkv, 4 gate-reused pairs, both steps of 12 test pairs, sample 2 |
| R012 | 0.138889 | % | worst_of | share | measured | csm20s.mkv, 4 gate-reused pairs, both steps of 12 test pairs, sample 2 |
| R013 | 0.0382186 | % | worst_of | share | measured | violet20s.mkv, 7 gate-reused pairs, both steps of 12 test pairs, sampl |
| R014 | 0.0130691 | % | worst_of | share | measured | violet20s.mkv, 7 gate-reused pairs, both steps of 12 test pairs, sampl |
| R015 | 0.174805 | % | worst_of | share | measured | csm20s.mkv, 5 gate-reused pairs, both steps of 16 test pairs, sample 3 |
| R016 | 0.157998 | % | worst_of | share | measured | csm20s.mkv, 5 gate-reused pairs, both steps of 16 test pairs, sample 3 |
| R017 | 0.0831887 | % | worst_of | share | measured | violet20s.mkv, 11 gate-reused pairs, both steps of 16 test pairs, samp |
| R018 | 0.00449701 | % | worst_of | share | measured | violet20s.mkv, 11 gate-reused pairs, both steps of 16 test pairs, samp |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-defaults-material.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| M001 | 44.02 | ms | median | frame_time | measured | bd_csm_same.mkv, null sink, rounds 2-3 of one session, 539 frames, arm |
| M002 | 38.38 | ms | median | frame_time | measured | bd_csm_same.mkv, null sink, rounds 2-3 of one session, 539 frames, arm |
| M004 | 38.02 | ms | median | frame_time | measured | bd_csm_same.mkv, null sink, rounds 2-3 of one session, 539 frames, arm |
| M005 | 34.56 | ms | median | frame_time | measured | bd_csm_same.mkv, null sink, rounds 2-3 of one session, 539 frames, arm |
| M007 | 33.46 | ms | median | frame_time | measured | native1440_20s.mkv, null sink, rounds 2-3 of one session, 495 frames,  |
| M008 | 29.04 | ms | median | frame_time | measured | native1440_20s.mkv, null sink, rounds 2-3 of one session, 495 frames,  |
| M010 | 31.87 | ms | median | frame_time | measured | native1440_20s.mkv, null sink, rounds 2-3 of one session, 495 frames,  |
| M011 | 28.79 | ms | median | frame_time | measured | native1440_20s.mkv, null sink, rounds 2-3 of one session, 495 frames,  |
| M013 | 33.05 | ms | median | frame_time | measured | violet1440.mkv, null sink, rounds 2-3 of one session, 494 frames, arm  |
| M014 | 28.2 | ms | median | frame_time | measured | violet1440.mkv, null sink, rounds 2-3 of one session, 494 frames, arm  |
| R001 | -5.64 | ms | median |  | derived | bd_csm_same.mkv, null sink, rounds 2-3 of one session, 539 frames, arm |
| R002 | -3.46 | ms | median |  | derived | bd_csm_same.mkv, null sink, rounds 2-3 of one session, 539 frames, arm |
| R003 | -4.42 | ms | median |  | derived | native1440_20s.mkv, null sink, rounds 2-3 of one session, 495 frames,  |
| R004 | -3.08 | ms | median |  | derived | native1440_20s.mkv, null sink, rounds 2-3 of one session, 495 frames,  |
| R005 | -4.85 | ms | median |  | derived | violet1440.mkv, null sink, rounds 2-3 of one session, 494 frames, arm  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-encoder-delta.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| ED001 | 52.39 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session |
| ED002 | 31.47 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session |
| ED003 | 52.59 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session |
| ED004 | 31.54 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session |
| ED005 | 0.2 | ms | median |  | assumed | bd_violet20s, null sink, rounds 2-3 of one session |
| ED006 | 0.07 | ms | median |  | assumed | bd_violet20s, null sink, rounds 2-3 of one session |
| ED007 | 1.66476 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session |
| ED008 | 1.66741 | x | median |  | derived | bd_violet20s, nvenc sink, rounds 2-3 of one session |
| ED009 | 52.37 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session |
| ED010 | 31.59 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session |
| ED011 | 52.48 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session |
| ED012 | 31.62 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session |
| ED013 | 0.11 | ms | median |  | assumed | bd_csm_same, null sink, rounds 2-3 of one session |
| ED014 | 0.03 | ms | median |  | assumed | bd_csm_same, null sink, rounds 2-3 of one session |
| ED015 | 1.6578 | x | median |  | derived | bd_csm_same, null sink, rounds 2-3 of one session |
| ED016 | 1.65971 | x | median |  | derived | bd_csm_same, nvenc sink, rounds 2-3 of one session |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-epilogue-fold-pair.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| EF001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, fold=0 vs fold=1 epilogue, one |
| EF002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, fold=0 vs fold=1 epilogue, one |
| EF003 | 0.732422 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, fold=0 vs fold=1 epilogue, one |
| EF004 | 6 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, fold=0 vs fold=1 epilogue, one |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-epilogue-fold.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| AB001 | 33.37 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |
| AB002 | 33.27 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |
| AB003 | 1.00301 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |
| E001 | 1.832 | ms | median |  | measured | bd_violet20s.mkv frame 169 through the app's own yuv420p10_to_tensor,  |
| E002 | 1.772 | ms | median |  | measured | bd_violet20s.mkv frame 169 through the app's own yuv420p10_to_tensor,  |
| E003 | 29.48 | ms | median |  | measured | bd_violet20s.mkv frame 169 through the app's own yuv420p10_to_tensor,  |
| E004 | 28.825 | ms | median |  | measured | bd_violet20s.mkv frame 169 through the app's own yuv420p10_to_tensor,  |
| E005 | 0.02898 | % | single | codes | measured | bd_violet20s.mkv frame 169 through the app's own yuv420p10_to_tensor,  |
| E006 | 28.8 | ms | median | hops_phase | measured | bd_violet20s.mkv, 494-frame render, null sink, arms alternating in one |
| E007 | 28.6 | ms | median | hops_phase | measured | bd_violet20s.mkv, 494-frame render, null sink, arms alternating in one |
| E008 | 48.68 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, arms alternating in one |
| E009 | 48.46 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, arms alternating in one |
| EF001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, fold=0 vs fold=1 epilogue, one |
| EF002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, fold=0 vs fold=1 epilogue, one |
| EF003 | 0.732422 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, fold=0 vs fold=1 epilogue, one |
| EF004 | 6 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, fold=0 vs fold=1 epilogue, one |
| R001 | -0.06 | ms | median |  | derived | bd_violet20s.mkv frame 169 through the app's own yuv420p10_to_tensor,  |
| R002 | -0.655 | ms | median |  | derived | bd_violet20s.mkv frame 169 through the app's own yuv420p10_to_tensor,  |
| R003 | -0.2 | ms | median |  | derived | bd_violet20s.mkv, 494-frame render, null sink, arms alternating in one |
| R004 | -0.22 | ms | median |  | derived | bd_violet20s.mkv, 494-frame render, null sink, arms alternating in one |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-frame-accounting.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| A001 | 58.81 | ms | mean |  | measured | bd_csm_same20s.mkv, fp16, reuse off, 539 frames of one run |
| A002 | 59.03 | ms | mean |  | measured | bd_csm_same20s.mkv, fp16, reuse off, 539 frames of one run |
| A003 | 59.21 | ms | mean |  | measured | bd_csm_same20s.mkv, fp16, reuse off, 539 frames of one run |
| A004 | 3.8 | ms | mean |  | measured | bd_csm_same20s.mkv, fp16, reuse off, 539 frames of one run |
| A005 | 46.53 | ms | mean |  | measured | bd_csm_same20s.mkv, int8, reuse off, 539 frames of one run |
| A006 | 58.94 | ms | mean |  | measured | bd_csm_same20s.mkv, int8, reuse off, 539 frames of one run |
| A007 | 59.1 | ms | mean |  | measured | bd_csm_same20s.mkv, int8, reuse off, 539 frames of one run |
| A008 | 38.6 | ms | mean |  | measured | bd_csm_same20s.mkv, int8, reuse off, 539 frames of one run |
| A009 | 3.52 | ms | mean |  | measured | bd_csm_same20s.mkv, int8, reuse off, 539 frames of one run |
| A010 | 58.84 | ms | mean |  | measured | bd_violet20s20s.mkv, fp16, reuse off, 494 frames of one run |
| A011 | 59.05 | ms | mean |  | measured | bd_violet20s20s.mkv, fp16, reuse off, 494 frames of one run |
| A012 | 59.32 | ms | mean |  | measured | bd_violet20s20s.mkv, fp16, reuse off, 494 frames of one run |
| A013 | 3.79 | ms | mean |  | measured | bd_violet20s20s.mkv, fp16, reuse off, 494 frames of one run |
| A014 | 51.85 | ms | mean |  | measured | bd_violet20s20s.mkv, int8, reuse off, 494 frames of one run |
| A015 | 67.32 | ms | mean |  | measured | bd_violet20s20s.mkv, int8, reuse off, 494 frames of one run |
| A016 | 67.55 | ms | mean |  | measured | bd_violet20s20s.mkv, int8, reuse off, 494 frames of one run |
| A017 | 44.9 | ms | mean |  | measured | bd_violet20s20s.mkv, int8, reuse off, 494 frames of one run |
| A018 | 3.87 | ms | mean |  | measured | bd_violet20s20s.mkv, int8, reuse off, 494 frames of one run |
| LW01 | 16.82 | s | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse |
| LW02 | 17.436 | s | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse |
| LW03 | 35.52 | ms | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse |
| LW04 | 34.08 | ms | single |  | measured | a full 495-frame null-sink render, int8 fit, no temporal reuse |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-grid-k-ladder.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| GK001 | 0.05998 | % | worst_of | gross_error_share | measured | 2x-anifilm-compact.pth, three held-out frames, worst of the three |
| GK002 | 0.04556 | % | worst_of | gross_error_share | measured | 2x-anifilm-compact.pth, three held-out frames, worst of the three |
| GK003 | 0.00047 | % | worst_of | gross_error_share | measured | 2x-anifilm-compact.pth, three held-out frames, worst of the three |
| GK004 | 0.00286 | % | worst_of | gross_error_share | measured | 2x-anifilm-compact.pth, three held-out frames, worst of the three |
| GK005 | 0.00256 | % | worst_of | gross_error_share | measured | 2x-anifilm-compact.pth, three held-out frames, worst of the three |
| GK006 | 0.01708 | % | worst_of | gross_error_share | measured | 2x-anifilm-compact.pth, three held-out frames, worst of the three |
| GK007 | 8e-05 | % | worst_of | gross_error_share | measured | 2x-AniScale.pth, three held-out frames, worst of the three |
| GK008 | 0.00018 | % | worst_of | gross_error_share | measured | 2x-AniScale.pth, three held-out frames, worst of the three |
| GK009 | 0 | % | worst_of | gross_error_share | measured | 2x-AniScale.pth, three held-out frames, worst of the three |
| GK010 | 5e-05 | % | worst_of | gross_error_share | measured | 2x-AniScale.pth, three held-out frames, worst of the three |
| GK011 | 4e-05 | % | worst_of | gross_error_share | measured | 2x-AniScale.pth, three held-out frames, worst of the three |
| GK012 | 0.00019 | % | worst_of | gross_error_share | measured | 2x-AniScale.pth, three held-out frames, worst of the three |
| GK013 | 0.00117 | % | worst_of | gross_error_share | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, three held-out frames, worst o |
| GK014 | 0.00101 | % | worst_of | gross_error_share | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, three held-out frames, worst o |
| GK015 | 0.0001 | % | worst_of | gross_error_share | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, three held-out frames, worst o |
| GK016 | 0.00024 | % | worst_of | gross_error_share | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, three held-out frames, worst o |
| GK017 | 4e-05 | % | worst_of | gross_error_share | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, three held-out frames, worst o |
| GK018 | 0.0004 | % | worst_of | gross_error_share | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, three held-out frames, worst o |
| GK019 | 0.01136 | % | worst_of | gross_error_share | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, worst of the three |
| GK020 | 0.01264 | % | worst_of | gross_error_share | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, worst of the three |
| GK021 | 0.00024 | % | worst_of | gross_error_share | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, worst of the three |
| GK022 | 0.00188 | % | worst_of | gross_error_share | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, worst of the three |
| GK023 | 0.00426 | % | worst_of | gross_error_share | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, worst of the three |
| GK024 | 0.03094 | % | worst_of | gross_error_share | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, worst of the three |
| GK025 | 0.01098 | % | worst_of | gross_error_share | measured | 2x-LD-Anime-Compact.pth, three held-out frames, worst of the three |
| GK026 | 0.0091 | % | worst_of | gross_error_share | measured | 2x-LD-Anime-Compact.pth, three held-out frames, worst of the three |
| GK027 | 8e-05 | % | worst_of | gross_error_share | measured | 2x-LD-Anime-Compact.pth, three held-out frames, worst of the three |
| GK028 | 0.00055 | % | worst_of | gross_error_share | measured | 2x-LD-Anime-Compact.pth, three held-out frames, worst of the three |
| GK029 | 0.00016 | % | worst_of | gross_error_share | measured | 2x-LD-Anime-Compact.pth, three held-out frames, worst of the three |
| GK030 | 0.00193 | % | worst_of | gross_error_share | measured | 2x-LD-Anime-Compact.pth, three held-out frames, worst of the three |
| GK031 | 0.02842 | % | worst_of | gross_error_share | measured | 2x-sudo-UltraCompact(1).pth, three held-out frames, worst of the three |
| GK032 | 0.02464 | % | worst_of | gross_error_share | measured | 2x-sudo-UltraCompact(1).pth, three held-out frames, worst of the three |
| GK033 | 0.00063 | % | worst_of | gross_error_share | measured | 2x-sudo-UltraCompact(1).pth, three held-out frames, worst of the three |
| GK034 | 0.00025 | % | worst_of | gross_error_share | measured | 2x-sudo-UltraCompact(1).pth, three held-out frames, worst of the three |
| GK035 | 0.00063 | % | worst_of | gross_error_share | measured | 2x-sudo-UltraCompact(1).pth, three held-out frames, worst of the three |
| GK036 | 0.00134 | % | worst_of | gross_error_share | measured | 2x-sudo-UltraCompact(1).pth, three held-out frames, worst of the three |
| GK037 | 0.06497 | % | worst_of | gross_error_share | measured | 2x.StarSample.V1.0(2).pth, three held-out frames, worst of the three |
| GK038 | 0.06103 | % | worst_of | gross_error_share | measured | 2x.StarSample.V1.0(2).pth, three held-out frames, worst of the three |
| GK039 | 0.00398 | % | worst_of | gross_error_share | measured | 2x.StarSample.V1.0(2).pth, three held-out frames, worst of the three |
| GK040 | 0.00102 | % | worst_of | gross_error_share | measured | 2x.StarSample.V1.0(2).pth, three held-out frames, worst of the three |
| GK041 | 0.0011 | % | worst_of | gross_error_share | measured | 2x.StarSample.V1.0(2).pth, three held-out frames, worst of the three |
| GK042 | 0.00305 | % | worst_of | gross_error_share | measured | 2x.StarSample.V1.0(2).pth, three held-out frames, worst of the three |
| GK043 | 0.30206 | % | worst_of | gross_error_share | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames, worst of the three |
| GK044 | 0.15887 | % | worst_of | gross_error_share | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames, worst of the three |
| GK045 | 0.0166 | % | worst_of | gross_error_share | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames, worst of the three |
| GK046 | 0.00545 | % | worst_of | gross_error_share | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames, worst of the three |
| GK047 | 0.00535 | % | worst_of | gross_error_share | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames, worst of the three |
| GK048 | 0.01395 | % | worst_of | gross_error_share | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames, worst of the three |
| GK049 | 0.09822 | % | worst_of | gross_error_share | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, three held-out frames, worst of t |
| GK050 | 0.07597 | % | worst_of | gross_error_share | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, three held-out frames, worst of t |
| GK051 | 0.00593 | % | worst_of | gross_error_share | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, three held-out frames, worst of t |
| GK052 | 0.0016 | % | worst_of | gross_error_share | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, three held-out frames, worst of t |
| GK053 | 0.00141 | % | worst_of | gross_error_share | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, three held-out frames, worst of t |
| GK054 | 0.00211 | % | worst_of | gross_error_share | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, three held-out frames, worst of t |
| GK055 | 0.87628 | % | worst_of | gross_error_share | measured | 2x_GarfieldJr_net_g_51000.pth, three held-out frames, worst of the thr |
| GK056 | 0.24345 | % | worst_of | gross_error_share | measured | 2x_GarfieldJr_net_g_51000.pth, three held-out frames, worst of the thr |
| GK057 | 0.00303 | % | worst_of | gross_error_share | measured | 2x_GarfieldJr_net_g_51000.pth, three held-out frames, worst of the thr |
| GK058 | 0.01565 | % | worst_of | gross_error_share | measured | 2x_GarfieldJr_net_g_51000.pth, three held-out frames, worst of the thr |
| GK059 | 0.00289 | % | worst_of | gross_error_share | measured | 2x_GarfieldJr_net_g_51000.pth, three held-out frames, worst of the thr |
| GK060 | 0.04362 | % | worst_of | gross_error_share | measured | 2x_GarfieldJr_net_g_51000.pth, three held-out frames, worst of the thr |
| GK061 | 0.01558 | % | worst_of | gross_error_share | measured | 2xGT-v2-evA-01.pth, three held-out frames, worst of the three |
| GK062 | 0.01012 | % | worst_of | gross_error_share | measured | 2xGT-v2-evA-01.pth, three held-out frames, worst of the three |
| GK063 | 0.00055 | % | worst_of | gross_error_share | measured | 2xGT-v2-evA-01.pth, three held-out frames, worst of the three |
| GK064 | 0.0002 | % | worst_of | gross_error_share | measured | 2xGT-v2-evA-01.pth, three held-out frames, worst of the three |
| GK065 | 0.0003 | % | worst_of | gross_error_share | measured | 2xGT-v2-evA-01.pth, three held-out frames, worst of the three |
| GK066 | 0.0075 | % | worst_of | gross_error_share | measured | 2xGT-v2-evA-01.pth, three held-out frames, worst of the three |
| GK067 | 1e-05 | % | worst_of | gross_error_share | measured | 2xHFA2k_compact_multijpg(1).pth, three held-out frames, worst of the t |
| GK068 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2k_compact_multijpg(1).pth, three held-out frames, worst of the t |
| GK069 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2k_compact_multijpg(1).pth, three held-out frames, worst of the t |
| GK070 | 2e-05 | % | worst_of | gross_error_share | measured | 2xHFA2k_compact_multijpg(1).pth, three held-out frames, worst of the t |
| GK071 | 1e-05 | % | worst_of | gross_error_share | measured | 2xHFA2k_compact_multijpg(1).pth, three held-out frames, worst of the t |
| GK072 | 0.00013 | % | worst_of | gross_error_share | measured | 2xHFA2k_compact_multijpg(1).pth, three held-out frames, worst of the t |
| GK073 | 0.07609 | % | worst_of | gross_error_share | measured | 2xHFA2k_LUDVAE_compact(2).pth, three held-out frames, worst of the thr |
| GK074 | 0.0904 | % | worst_of | gross_error_share | measured | 2xHFA2k_LUDVAE_compact(2).pth, three held-out frames, worst of the thr |
| GK075 | 0.04478 | % | worst_of | gross_error_share | measured | 2xHFA2k_LUDVAE_compact(2).pth, three held-out frames, worst of the thr |
| GK076 | 0.04433 | % | worst_of | gross_error_share | measured | 2xHFA2k_LUDVAE_compact(2).pth, three held-out frames, worst of the thr |
| GK077 | 0.15107 | % | worst_of | gross_error_share | measured | 2xHFA2k_LUDVAE_compact(2).pth, three held-out frames, worst of the thr |
| GK078 | 0.27895 | % | worst_of | gross_error_share | measured | 2xHFA2k_LUDVAE_compact(2).pth, three held-out frames, worst of the thr |
| GK079 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2kAVCCompact(1).pth, three held-out frames, worst of the three |
| GK080 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2kAVCCompact(1).pth, three held-out frames, worst of the three |
| GK081 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2kAVCCompact(1).pth, three held-out frames, worst of the three |
| GK082 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2kAVCCompact(1).pth, three held-out frames, worst of the three |
| GK083 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2kAVCCompact(1).pth, three held-out frames, worst of the three |
| GK084 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2kAVCCompact(1).pth, three held-out frames, worst of the three |
| GK085 | 0.06643 | % | worst_of | gross_error_share | measured | 2xken-v1-evA-01.pth, three held-out frames, worst of the three |
| GK086 | 0.04341 | % | worst_of | gross_error_share | measured | 2xken-v1-evA-01.pth, three held-out frames, worst of the three |
| GK087 | 0.01409 | % | worst_of | gross_error_share | measured | 2xken-v1-evA-01.pth, three held-out frames, worst of the three |
| GK088 | 0.00373 | % | worst_of | gross_error_share | measured | 2xken-v1-evA-01.pth, three held-out frames, worst of the three |
| GK089 | 0.03105 | % | worst_of | gross_error_share | measured | 2xken-v1-evA-01.pth, three held-out frames, worst of the three |
| GK090 | 0.17585 | % | worst_of | gross_error_share | measured | 2xken-v1-evA-01.pth, three held-out frames, worst of the three |
| GK091 | 6e-05 | % | worst_of | gross_error_share | measured | WoEiCS_2x(1).pth, three held-out frames, worst of the three |
| GK092 | 1e-05 | % | worst_of | gross_error_share | measured | WoEiCS_2x(1).pth, three held-out frames, worst of the three |
| GK093 | 1e-05 | % | worst_of | gross_error_share | measured | WoEiCS_2x(1).pth, three held-out frames, worst of the three |
| GK094 | 1e-05 | % | worst_of | gross_error_share | measured | WoEiCS_2x(1).pth, three held-out frames, worst of the three |
| GK095 | 1e-05 | % | worst_of | gross_error_share | measured | WoEiCS_2x(1).pth, three held-out frames, worst of the three |
| GK096 | 1e-05 | % | worst_of | gross_error_share | measured | WoEiCS_2x(1).pth, three held-out frames, worst of the three |
| GK097 | 5e-05 | % | worst_of | gross_error_share | measured | 1x-AnimeUndeint-Compact(1).pth, three held-out frames, worst of the th |
| GK098 | 0 | % | worst_of | gross_error_share | measured | 1x-AnimeUndeint-Compact(1).pth, three held-out frames, worst of the th |
| GK099 | 0 | % | worst_of | gross_error_share | measured | 1x-AnimeUndeint-Compact(1).pth, three held-out frames, worst of the th |
| GK100 | 0 | % | worst_of | gross_error_share | measured | 1x-AnimeUndeint-Compact(1).pth, three held-out frames, worst of the th |
| GK101 | 5e-05 | % | worst_of | gross_error_share | measured | 1x-AnimeUndeint-Compact(1).pth, three held-out frames, worst of the th |
| GK102 | 0 | % | worst_of | gross_error_share | measured | 1x-AnimeUndeint-Compact(1).pth, three held-out frames, worst of the th |
| GK103 | 0.00145 | % | worst_of | gross_error_share | measured | 1x-BleedOut-Compact.pth, three held-out frames, worst of the three |
| GK104 | 0 | % | worst_of | gross_error_share | measured | 1x-BleedOut-Compact.pth, three held-out frames, worst of the three |
| GK105 | 0 | % | worst_of | gross_error_share | measured | 1x-BleedOut-Compact.pth, three held-out frames, worst of the three |
| GK106 | 0 | % | worst_of | gross_error_share | measured | 1x-BleedOut-Compact.pth, three held-out frames, worst of the three |
| GK107 | 0 | % | worst_of | gross_error_share | measured | 1x-BleedOut-Compact.pth, three held-out frames, worst of the three |
| GK108 | 0 | % | worst_of | gross_error_share | measured | 1x-BleedOut-Compact.pth, three held-out frames, worst of the three |
| GK109 | 0.09664 | % | worst_of | gross_error_share | measured | 1x-BroadcastToStudio_Compact(1).pth, three held-out frames, worst of t |
| GK110 | 0.06298 | % | worst_of | gross_error_share | measured | 1x-BroadcastToStudio_Compact(1).pth, three held-out frames, worst of t |
| GK111 | 0.00183 | % | worst_of | gross_error_share | measured | 1x-BroadcastToStudio_Compact(1).pth, three held-out frames, worst of t |
| GK112 | 0.00178 | % | worst_of | gross_error_share | measured | 1x-BroadcastToStudio_Compact(1).pth, three held-out frames, worst of t |
| GK113 | 0.00492 | % | worst_of | gross_error_share | measured | 1x-BroadcastToStudio_Compact(1).pth, three held-out frames, worst of t |
| GK114 | 0.02513 | % | worst_of | gross_error_share | measured | 1x-BroadcastToStudio_Compact(1).pth, three held-out frames, worst of t |
| GK115 | 0 | % | worst_of | gross_error_share | measured | 1x-Dotzilla-Compact.pth, three held-out frames, worst of the three |
| GK116 | 0 | % | worst_of | gross_error_share | measured | 1x-Dotzilla-Compact.pth, three held-out frames, worst of the three |
| GK117 | 0 | % | worst_of | gross_error_share | measured | 1x-Dotzilla-Compact.pth, three held-out frames, worst of the three |
| GK118 | 0 | % | worst_of | gross_error_share | measured | 1x-Dotzilla-Compact.pth, three held-out frames, worst of the three |
| GK119 | 0 | % | worst_of | gross_error_share | measured | 1x-Dotzilla-Compact.pth, three held-out frames, worst of the three |
| GK120 | 0 | % | worst_of | gross_error_share | measured | 1x-Dotzilla-Compact.pth, three held-out frames, worst of the three |
| GK121 | 1.5394 | % | worst_of | gross_error_share | measured | 1x-Epsilon-one-compact(3).pth, three held-out frames, worst of the thr |
| GK122 | 1.0937 | % | worst_of | gross_error_share | measured | 1x-Epsilon-one-compact(3).pth, three held-out frames, worst of the thr |
| GK123 | 0.09616 | % | worst_of | gross_error_share | measured | 1x-Epsilon-one-compact(3).pth, three held-out frames, worst of the thr |
| GK124 | 0.06655 | % | worst_of | gross_error_share | measured | 1x-Epsilon-one-compact(3).pth, three held-out frames, worst of the thr |
| GK125 | 0.09978 | % | worst_of | gross_error_share | measured | 1x-Epsilon-one-compact(3).pth, three held-out frames, worst of the thr |
| GK126 | 0.09785 | % | worst_of | gross_error_share | measured | 1x-Epsilon-one-compact(3).pth, three held-out frames, worst of the thr |
| GK127 | 0.141 | % | worst_of | gross_error_share | measured | realesr-animevideov3(1).pth, three held-out frames, worst of the three |
| GK128 | 0.12458 | % | worst_of | gross_error_share | measured | realesr-animevideov3(1).pth, three held-out frames, worst of the three |
| GK129 | 0.05038 | % | worst_of | gross_error_share | measured | realesr-animevideov3(1).pth, three held-out frames, worst of the three |
| GK130 | 0.00709 | % | worst_of | gross_error_share | measured | realesr-animevideov3(1).pth, three held-out frames, worst of the three |
| GK131 | 0.04456 | % | worst_of | gross_error_share | measured | realesr-animevideov3(1).pth, three held-out frames, worst of the three |
| GK132 | 0.02875 | % | worst_of | gross_error_share | measured | realesr-animevideov3(1).pth, three held-out frames, worst of the three |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-grid-k-perlayer.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PK001 | 0.000106 | % | mean |  | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, mean share |
| PK002 | 2.7e-05 | % | mean |  | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, mean share |
| PK003 | 0.003283 | % | mean |  | measured | realesr-animevideov3(1).pth, three held-out frames, mean share |
| PK004 | 0.001415 | % | mean |  | measured | realesr-animevideov3(1).pth, three held-out frames, mean share |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-grid-k.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| GB001 | 0.0035325 | % | worst_of |  | measured | base vs fp16 |
| GB002 | 0 | count | single |  | measured | base vs fp16 |
| GB003 | 2.22461 | levels | max |  | measured | base vs fp16 |
| GB004 | 24 | levels | max |  | measured | base vs fp16 |
| GK001 | 0.00125386 | % | worst_of |  | measured | k2 vs fp16 |
| GK002 | 0 | count | single |  | measured | k2 vs fp16 |
| GK003 | 1.87842 | levels | max |  | measured | k2 vs fp16 |
| GK004 | 19 | levels | max |  | measured | k2 vs fp16 |
| GM001 | 0.00624518 | % | worst_of |  | measured | k2 vs base |
| GM002 | 0 | count | single |  | measured | k2 vs base |
| GM003 | 2.50781 | levels | max |  | measured | k2 vs base |
| GM004 | 18 | levels | max |  | measured | k2 vs base |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-grid-pick-cost.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| KP001 | 6.05 | s | single |  | measured | one cold backend process each, same clip and model |
| KP002 | 7.49 | s | single |  | measured | one cold backend process each, same clip and model |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-head-conv.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| H001 | 3.788 | ms | mean | frame_time | measured | head conv 3->64 3x3 at 1920x1080, fp16, one process |
| H002 | 3.411 | ms | mean | frame_time | measured | head conv 3->64 3x3 at 1920x1080, fp16, one process |
| H003 | 3.29 | ms | mean | frame_time | measured | head conv 3->64 3x3 at 1920x1080, fp16, one process |
| H004 | 3.196 | ms | mean | frame_time | measured | head conv 3->64 3x3 at 1920x1080, fp16, one process |
| H005 | 3.663 | ms | mean | frame_time | measured | head conv with the engine's 3->8 padded input |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-head-fusion-pair.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| HF001 | 0.000180845 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, separate head+quantise vs one  |
| HF002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, separate head+quantise vs one  |
| HF003 | 1.92798 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, separate head+quantise vs one  |
| HF004 | 13 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, separate head+quantise vs one  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-head-fusion.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| H001 | 5.658 | ms | median | head_time | measured | bd_violet20s.mkv frame 169, 3 -> 64 head at 1920x1080, arm today: head |
| H002 | 3.813 | ms | median | head_time | measured | bd_violet20s.mkv frame 169, 3 -> 64 head at 1920x1080, arm head: cuDNN |
| H003 | 5.577 | ms | median | head_time | measured | bd_violet20s.mkv frame 169, 3 -> 64 head at 1920x1080, arm quantise: h |
| H004 | 0.662 | ms | median | head_time | measured | bd_violet20s.mkv frame 169, 3 -> 64 head at 1920x1080, arm fused: one  |
| H005 | 0.10239 | % | single | codes | measured | bd_violet20s.mkv frame 169, 3 -> 64 head at 1920x1080 |
| H006 | 44.45 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, head fused vs shipped,  |
| H007 | 39.18 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, head fused vs shipped,  |
| H008 | 6.2 | ms | median | head_phase | measured | bd_violet20s.mkv, 494-frame render, null sink, head fused vs shipped,  |
| H009 | 0.7 | ms | median | head_phase | measured | bd_violet20s.mkv, 494-frame render, null sink, head fused vs shipped,  |
| HF001 | 0.000180845 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, separate head+quantise vs one  |
| HF002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, separate head+quantise vs one  |
| HF003 | 1.92798 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, separate head+quantise vs one  |
| HF004 | 13 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, separate head+quantise vs one  |
| R001 | -4.996 | ms | median |  | derived | bd_violet20s.mkv frame 169, 3 -> 64 head at 1920x1080, arm fused: one  |
| R002 | -5.27 | ms | median |  | derived | bd_violet20s.mkv, 494-frame render, null sink, head fused vs shipped,  |
| R003 | -5.5 | ms | median |  | derived | bd_violet20s.mkv, 494-frame render, null sink, head fused vs shipped,  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-activation-entropy.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| EN05 | 1.2398 | ms | median |  | measured | a full decompress pass: write 132,710,400 int8 codes |
| EN06 | 0.8132 | ms | median |  | measured | a full decompress pass: write 132,710,400 int8 codes |
| EN07 | 0.7468 | ms | median |  | measured | a full decompress pass: write 132,710,400 int8 codes |
| EN08 | 3.4034 | count | max |  | measured | the sixteen intermediate activations of three frames (40, 169, 330), i |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-band-schedule.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| BS01 | 27.455 | ms | median |  | measured | the sixteen-hop int8 chain on one calibrated frame (1080p, 64 channels |
| BS02 | 43.651 | ms | median |  | measured | the sixteen-hop int8 chain on one calibrated frame (1080p, 64 channels |
| BS03 | 36.41 | ms | median |  | measured | the sixteen-hop int8 chain on one calibrated frame (1080p, 64 channels |
| BS04 | 33.961 | ms | median |  | measured | the sixteen-hop int8 chain on one calibrated frame (1080p, 64 channels |
| BS05 | 29.751 | ms | median |  | measured | the sixteen-hop int8 chain on one calibrated frame (1080p, 64 channels |
| BS06 | 28.952 | ms | median |  | measured | the sixteen-hop int8 chain on one calibrated frame (1080p, 64 channels |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-batch.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| Y001 | 1.769 | ms | median |  | measured | four consecutive frames' codes, one launch carrying 1, 2 or 3 of them |
| Y002 | 1.764 | ms | median |  | measured | four consecutive frames' codes, one launch carrying 1, 2 or 3 of them |
| Y003 | 1.763 | ms | median |  | measured | four consecutive frames' codes, one launch carrying 1, 2 or 3 of them |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-cache.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| C001 | 1.58 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, cache policy varied |
| C002 | 1.594 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, cache policy varied |
| C003 | 1.603 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, cache policy varied |
| C004 | 1.65 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, cache policy varied |
| C005 | 1.563 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, cache policy varied |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-constant.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| S001 | 0.0572 | ms | median |  | measured | one hop over a synthetic 256x256 code buffer, 0.07 Mpx |
| S002 | 0.2066 | ms | median |  | measured | one hop over a synthetic 512x512 code buffer, 0.26 Mpx |
| S003 | 0.8108 | ms | median |  | measured | one hop over a synthetic 1024x1024 code buffer, 1.05 Mpx |
| S004 | 1.5949 | ms | median |  | measured | one hop over a synthetic 1920x1080 code buffer, 2.07 Mpx |
| S005 | 5.9124 | ms | median |  | measured | one hop over a synthetic 3840x2160 code buffer, 8.29 Mpx |
| S006 | 0.0106 | ms | single | launch_constant | measured | the per-launch term implied by the two extreme frame sizes |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-csplit.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| X001 | 1.591 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, output channels split across CTAs |
| X002 | 2.632 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, output channels split across CTAs |
| X003 | 4.387 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, output channels split across CTAs |
| X004 | 2.058 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, output channels split across CTAs |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-dram.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| D001 | 132.84 | MB | single | the compulsory read of one hop's codes | measured | one hop launch of the int8 body, DRAM and L2 counters |
| D002 | 117.63 | MB | single | the write, minus what was still in L2 at kernel end | measured | one hop launch of the int8 body, DRAM and L2 counters |
| D003 | 1528 | MB | single | L2 traffic - 6.1x the DRAM traffic | measured | one hop launch of the int8 body, DRAM and L2 counters |
| D004 | 91.25 | % | single | L2 hit rate | measured | one hop launch of the int8 body, DRAM and L2 counters |
| D005 | 156.67 | GB/s | single | DRAM throughput during the launch | measured | one hop launch of the int8 body, DRAM and L2 counters |
| D006 | 1.6 | ms | single | the profiled launch's duration | measured | one hop launch of the int8 body, DRAM and L2 counters |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-fuse2.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| F201 | 3.407 | ms | median |  | measured | bd_violet20s frame 169 codes, two hops, padded buffers, two shipped Tr |
| F202 | 431.534 | ms | median |  | measured | bd_violet20s frame 169 codes, two hops, padded buffers, fused pair, on |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-graph.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| GC05 | 1.61 | ms | median |  | measured | 495 frames of bd_violet20s.mkv, 1080p -> 4K, int8 body, null sink (no  |
| GC06 | 0.193 | ms | median |  | measured | 495 frames of bd_violet20s.mkv, 1080p -> 4K, int8 body, null sink (no  |
| GC07 | 33.69 | ms | median |  | measured | 495 frames of bd_violet20s.mkv, 1080p -> 4K, int8 body, null sink (no  |
| GC08 | 33.675 | ms | median |  | measured | 495 frames of bd_violet20s.mkv, 1080p -> 4K, int8 body, null sink (no  |
| GC09 | 33.145 | ms | median |  | measured | 495 frames of bd_violet20s.mkv, 1080p -> 4K, int8 body, null sink (no  |
| GC10 | 33.12 | ms | median |  | measured | 495 frames of bd_violet20s.mkv, 1080p -> 4K, int8 body, null sink (no  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-halo-pair.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| HL001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, plain hop buffers vs zero-halo |
| HL002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, plain hop buffers vs zero-halo |
| HL003 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, plain hop buffers vs zero-halo |
| HL004 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, plain hop buffers vs zero-halo |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-halo.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| H001 | 26.485 | ms | median |  | measured | bd_violet20s.mkv frame 169, SIXTEEN hops chained, buffer layout varied |
| H002 | 25.795 | ms | median |  | measured | bd_violet20s.mkv frame 169, SIXTEEN hops chained, buffer layout varied |
| H003 | 0.08 | ms | median | border_zero | measured | bd_violet20s.mkv frame 169, SIXTEEN hops chained, buffer layout varied |
| H004 | 34.48 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, halo vs plain, arms alt |
| H005 | 33.5 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, halo vs plain, arms alt |
| HL001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, plain hop buffers vs zero-halo |
| HL002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, plain hop buffers vs zero-halo |
| HL003 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, plain hop buffers vs zero-halo |
| HL004 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, plain hop buffers vs zero-halo |
| R001 | 0.69 | ms | median |  | derived | bd_violet20s.mkv frame 169, SIXTEEN hops chained, buffer layout varied |
| R002 | -0.98 | ms | median |  | derived | bd_violet20s.mkv, 494-frame render, null sink, halo vs plain, arms alt |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-inline-compression.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| EN13 | 1.7 | % | median |  | measured | 495-frame null-sink renders, 2 interleaved rounds per arm |
| EN14 | 1.6 | x | single |  | measured | the same null-sink command measured twice in one session |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-loads.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| L001 | 1.756 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |
| L002 | 1.772 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |
| L003 | 2.696 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |
| R001 | 0.016 | ms | median |  | derived | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |
| R002 | 0.94 | ms | median |  | derived | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-mma.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| HT001 | 0.0425 | ms | median |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT002 | 44.13 | us | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT003 | 88.91 | % | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT004 | 78.72 | % | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT005 | 2.18 | % | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT006 | 1 | count | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT007 | 0.0378 | ms | median |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT008 | 38.21 | us | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT009 | 84.38 | % | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT010 | 0.0396 | ms | median |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT011 | 40.06 | us | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT012 | 79.7 | % | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT013 | 89.33 | % | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT014 | 42.3 | us | single |  | measured | one 16x64x64 output tile of bd_violet20s frame 169 codes at origin (ro |
| HT015 | 0 | count | single |  | measured | three 16x64x64 output tiles of bd_violet20s frame 169 codes |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-ncu.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| HP01 | 77.07 | % | single |  | measured | one launch of the shipped hop_padded_kernel on frame 169 codes, 1920x1 |
| HP02 | 76.94 | % | single |  | measured | one launch of the shipped hop_padded_kernel on frame 169 codes, 1920x1 |
| HP03 | 54.85 | % | single |  | measured | one launch of the shipped hop_padded_kernel on frame 169 codes, 1920x1 |
| HP04 | 1.86624e+07 | count | single |  | measured | one launch of the shipped hop_padded_kernel on frame 169 codes, 1920x1 |
| HP05 | 61.25 | % | single |  | measured | one launch of the shipped hop_padded_kernel on frame 169 codes, 1920x1 |
| N001 | 1.6 | ms | single | the kernel's own duration, profiled (not replayed timing) | measured | one hop launch of the int8 body, profiled by ncu inside the app's own  |
| N002 | 73.97 | % | single | Compute (SM) Throughput - the highest pipe | measured | one hop launch of the int8 body, profiled by ncu inside the app's own  |
| N003 | 55.98 | % | single | DRAM Throughput | measured | one hop launch of the int8 body, profiled by ncu inside the app's own  |
| N004 | 156.6 | GB/s | single | Memory Throughput, all levels | measured | one hop launch of the int8 body, profiled by ncu inside the app's own  |
| N005 | 91.32 | % | single | L2 Hit Rate | measured | one hop launch of the int8 body, profiled by ncu inside the app's own  |
| N006 | 22.3 | % | single | L1/TEX Hit Rate | measured | one hop launch of the int8 body, profiled by ncu inside the app's own  |
| N007 | 9.04 | count | single | Warp Cycles Per Issued Instruction | measured | one hop launch of the int8 body, profiled by ncu inside the app's own  |
| N008 | 0 | count | single | Local Memory Spilling Requests | measured | one hop launch of the int8 body, profiled by ncu inside the app's own  |
| OC01 | 33 | % | single |  | measured | one launch of hop_padded_kernel on frame 169 codes, 1920x1080 |
| OC02 | 57.8 | % | single |  | measured | one launch of hop_padded_kernel on frame 169 codes, 1920x1080 |
| OC03 | 126 | regs | single |  | measured | one launch of hop_padded_kernel on frame 169 codes, 1920x1080 |
| OC04 | 12.29 | KB | single |  | measured | one launch of hop_padded_kernel on frame 169 codes, 1920x1080 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-occupancy.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| O001 | 1.566 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O002 | 2.415 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O003 | 1.67 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O004 | 2.416 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O005 | 2.51 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O006 | 2.562 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O007 | 2.825 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O008 | 1.764 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O009 | 1.787 | ms | median |  | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O010 | 1.458 | ms | median | epilogue | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O011 | 1.479 | ms | median | epilogue | measured | one hop of the int8 body on its own codes, launch parameters varied |
| O012 | 1.57 | ms | median | epilogue | measured | one hop of the int8 body on its own codes, launch parameters varied |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-persistent.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| N001 | 1.703 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |
| N002 | 3.709 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |
| N003 | 2.251 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |
| R001 | 2.006 | ms | median |  | derived | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |
| R002 | 0.548 | ms | median |  | derived | bd_violet20s.mkv frame 169, ONE hop of the int8 body on its own codes, |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-prefetch.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| P001 | 1.546 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, load ORDER varied (arithmetic unc |
| P002 | 2.332 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, load ORDER varied (arithmetic unc |
| P003 | 3.108 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, load ORDER varied (arithmetic unc |
| P004 | 6.445 | ms | median | l2_vs_smem | measured | a scalar CUDA microbenchmark of the hop's address pattern: nine depend |
| P005 | 6.725 | ms | median | l2_vs_smem | measured | a scalar CUDA microbenchmark of the hop's address pattern: nine depend |
| P006 | 8.107 | ms | median | l2_vs_smem | measured | a scalar CUDA microbenchmark of the hop's address pattern: nine depend |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-roof.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| I001 | 1.6865 | ms | median |  | measured | bd_violet20s frame 169, one hop of the int8 body, addressing arms over |
| I002 | 1.6591 | ms | median |  | measured | bd_violet20s frame 169, one hop of the int8 body, addressing arms over |
| I003 | 1.6681 | ms | median |  | measured | bd_violet20s frame 169, one hop of the int8 body, addressing arms over |
| I901 | 1.01652 | x | median |  | derived | bd_violet20s frame 169, one hop of the int8 body, addressing arms over |
| I902 | 1.01103 | x | median |  | derived | bd_violet20s frame 169, one hop of the int8 body, addressing arms over |
| R001 | 1.551 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, one hop of the int8 body, decomposed, arm  |
| R002 | 1.073 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, one hop of the int8 body, decomposed, arm  |
| R003 | 1.072 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, one hop of the int8 body, decomposed, arm  |
| R004 | 0.485 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, one hop of the int8 body, decomposed, arm  |
| R005 | 0.018 | ms | median | hop_time | measured | bd_violet20s.mkv frame 169, one hop of the int8 body, decomposed, arm  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-row-reuse.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| RR01 | 8.785 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop, padded buffers, hop_masked, 9 g |
| RR02 | 13.84 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop, padded buffers, hop_rows_f2 |
| RR03 | 14.231 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop, padded buffers, hop_rows_f4 |
| RR04 | 13.959 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop, padded buffers, hop_rows_f8 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-sensitivity.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| HS01 | 2.4212 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS02 | 1.2092 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS03 | 0.944 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS04 | 0.5402 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS05 | 0.6238 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS06 | 0.6554 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS07 | 0.9398 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS08 | 0.7671 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS09 | 1.1231 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS10 | 1.2401 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS11 | 1.2509 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS12 | 1.5141 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS13 | 4.2985 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS14 | 96.1782 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS15 | 77.0915 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |
| HS16 | 25.6992 | % | worst_of |  | measured | the 16 body blocks of 2x-Futsuu-Anime(1).pth (conv 3x3 64->64 + PReLU) |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-separability.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| SP01 | 0.478 | count | median |  | measured | every (out,in) 3x3 kernel of the 18 conv layers in the checkpoint: 66, |
| SP02 | 20.5 | % | single |  | measured | every (out,in) 3x3 kernel of the 18 conv layers in the checkpoint: 66, |
| SP03 | 0.8 | % | single |  | measured | every (out,in) 3x3 kernel of the 18 conv layers in the checkpoint: 66, |
| SP04 | 45.9 | % | single |  | measured | every (out,in) 3x3 kernel of the 18 conv layers in the checkpoint: 66, |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-staging-async.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| SA01 | 6.963 | ms | median |  | measured | nine int8 taps per pixel over 1080x1920x64 codes, scalar sums (no MMA) |
| SA02 | 9.036 | ms | median |  | measured | nine int8 taps per pixel over 1080x1920x64 codes, scalar sums (no MMA) |
| SA03 | 7.18 | ms | median |  | measured | nine int8 taps per pixel over 1080x1920x64 codes, scalar sums (no MMA) |
| SA04 | 7.386 | ms | median |  | measured | nine int8 taps per pixel over 1080x1920x64 codes, scalar sums (no MMA) |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-store-residency.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| SR01 | 253.7 | GB/s | median |  | measured | one frame's int8 activation write: 1080x1920x64 codes = 132.7 MB, writ |
| SR02 | 456.7 | GB/s | median |  | measured | one frame's int8 activation write: 1080x1920x64 codes = 132.7 MB, writ |
| SR03 | 852.1 | GB/s | median |  | measured | one frame's int8 activation write: 1080x1920x64 codes = 132.7 MB, writ |
| SR04 | 990.4 | GB/s | median |  | measured | one frame's int8 activation write: 1080x1920x64 codes = 132.7 MB, writ |
| SR05 | 267.1 | GB/s | median |  | measured | one frame's int8 activation write: 1080x1920x64 codes = 132.7 MB, writ |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-tapreuse.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| U001 | 1.478 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, three rows loaded once then nine  |
| U002 | 19.895 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, three rows loaded once then nine  |
| U003 | 11.928 | ms | median |  | measured | bd_violet20s.mkv frame 169, one hop, three rows loaded once then nine  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-tile-reuse.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| TR01 | 0 | % | mean |  | measured | 494 consecutive frame pairs of bd_violet20s.mkv decoded to 8-bit luma  |
| TR02 | 0 | % | mean |  | measured | 494 consecutive frame pairs of bd_violet20s.mkv decoded to 8-bit luma  |
| TR03 | 0 | % | mean |  | measured | 494 consecutive frame pairs of bd_violet20s.mkv decoded to 8-bit luma  |
| TR04 | 0 | % | mean |  | measured | 494 consecutive frame pairs of bd_violet20s.mkv decoded to 8-bit luma  |
| TR05 | 1.2788e+06 | count | mean |  | measured | 494 consecutive frame pairs of bd_violet20s.mkv decoded to 8-bit luma  |
| TR06 | 0 | % | mean |  | measured | 95 consecutive frame pairs of id_gapless.mkv (ffv1, 1080p) |
| TR07 | 1 | x | single |  | measured | frame 0 against itself |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-tile-sweep.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| TS01 | 2.6961 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop on zero-haloed buffers, bm64_w4 |
| TS02 | 1.639 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop on zero-haloed buffers, bm128_w4 |
| TS03 | 2.085 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop on zero-haloed buffers, bm256_w4 |
| TS04 | 2.7103 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop on zero-haloed buffers, bm128_w8 |
| TS05 | 2.0627 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop on zero-haloed buffers, bm256_w8 |
| TS06 | 1.8915 | ms | median |  | measured | bd_violet20s frame 169 codes, one hop on zero-haloed buffers, bm128_w2 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-tiles.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| T001 | 1.59 | ms | median | hop_time | measured | one hop of the int8 body, buffer layout and CTA tile shape varied |
| T002 | 1.552 | ms | median | hop_time | measured | one hop of the int8 body, buffer layout and CTA tile shape varied |
| T003 | 1.504 | ms | median | hop_time | measured | one hop of the int8 body, buffer layout and CTA tile shape varied |
| T004 | 1.55 | ms | median | hop_time | measured | one hop of the int8 body, buffer layout and CTA tile shape varied |
| T005 | 1.617 | ms | median | hop_time | measured | one hop of the int8 body, buffer layout and CTA tile shape varied |
| T006 | 1.548 | ms | median | hop_time | measured | one hop of the int8 body, buffer layout and CTA tile shape varied |
| T007 | 1.757 | ms | median | hop_time | measured | one hop of the int8 body, buffer layout and CTA tile shape varied |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-traverse.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| V001 | 26.551 | ms | median |  | measured | bd_violet20s.mkv frame 169, sixteen hops chained, CTA traversal order  |
| V002 | 26.577 | ms | median |  | measured | bd_violet20s.mkv frame 169, sixteen hops chained, CTA traversal order  |
| V003 | 26.446 | ms | median |  | measured | bd_violet20s.mkv frame 169, sixteen hops chained, CTA traversal order  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-hop-unexplored-levers.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| UN01 | 0.9881 | x | median |  | measured | the shipped sixteen-hop chain, interleaved arms, same session |
| UN02 | 0.9989 | x | median |  | measured | the shipped sixteen-hop chain, interleaved arms, same session |
| UN03 | 0.9753 | x | median |  | measured | the shipped sixteen-hop chain, interleaved arms, same session |
| UN04 | 0.9536 | x | median |  | measured | the shipped sixteen-hop chain, interleaved arms, same session |
| UN05 | 1.958 | ms | mean |  | measured | one 4K yuv420p payload = 12,441,600 bytes |
| UN06 | 2805 | count | single |  | measured | one memory-bound and one compute-bound kernel, 9 s each |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-ink-lift.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| IK001 | -0.2336 | levels | mean |  | measured | violet_5.rgb, the dark line core (luma < 0.2) |
| IK002 | -0.2635 | levels | mean |  | measured | violet_5.rgb, the dark line core (luma < 0.2) |
| IK003 | 0.5352 | levels | mean |  | measured | violet_5.rgb, the dark line core (luma < 0.2) |
| IK004 | 0.8382 | levels | mean |  | measured | violet_5.rgb, the dark line core (luma < 0.2) |
| IK005 | 0.130807 | % | single |  | measured | violet_5.rgb, the dark line core (luma < 0.2) |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-live.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.003 | % | worst_of | share | measured | smoke clip 1 s, 1920x1080 -> 2160p, gate on, int8 ACCEPTED |
| R002 | 13 | levels | max | peak | measured | smoke clip 1 s, 1920x1080 -> 2160p, gate on, int8 ACCEPTED |
| R003 | 37.9 | ms | mean | body_time | measured | smoke clip 1 s, 1920x1080 -> 2160p, gate on, int8 ACCEPTED |
| R004 | 37.5 | ms | mean | frame_time | measured | smoke clip 1 s, 1920x1080 -> 2160p, gate on, int8 ACCEPTED |
| R005 | 0.058 | % | worst_of | share | measured | Violet Evergarden 20 s, 1920x1080 -> 2160p, gate on, int8 refused |
| R006 | 37 | levels | max | peak | measured | Violet Evergarden 20 s, 1920x1080 -> 2160p, gate on, int8 refused |
| R007 | 69.8 | % | single | reuse_share | measured | Violet Evergarden 20 s, 1920x1080 -> 2160p, gate on, int8 refused |
| R008 | 35.12 | ms | mean | frame_time | measured | Violet Evergarden 20 s, 1920x1080 -> 2160p, gate on, int8 refused |
| R009 | 9.61 | levels | p90 | reference_delta | measured | Violet Evergarden 20 s, 1920x1080 -> 2160p, gate on, int8 refused |
| R010 | 20.8 | % | single | reuse_share | measured | Chainsaw Man 20 s, 1920x1080 -> 2160p, gate on, int8 refused |
| R011 | 47.58 | ms | mean | frame_time | measured | Chainsaw Man 20 s, 1920x1080 -> 2160p, gate on, int8 refused |
| R012 | 0.66 | levels | p90 | reference_delta | measured | Chainsaw Man 20 s, 1920x1080 -> 2160p, gate on, int8 refused |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-pack-ring-pair.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PK001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, per-frame tobytes vs pinned ri |
| PK002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, per-frame tobytes vs pinned ri |
| PK003 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, per-frame tobytes vs pinned ri |
| PK004 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, per-frame tobytes vs pinned ri |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-pack-ring.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| K001 | 34.42 | ms | median | loop | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, 494 frames, ar |
| K002 | 34.36 | ms | median | loop | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, 494 frames, ar |
| K004 | 4.36 | ms | median | pack | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, 494 frames, ar |
| K005 | 4.32 | ms | median | pack | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, 494 frames, ar |
| K101 | 34.54 | ms | median | loop | measured | bd_violet20s.mkv, nvenc sink, rounds 2-3 of one session, 494 frames, a |
| K102 | 34.61 | ms | median | loop | measured | bd_violet20s.mkv, nvenc sink, rounds 2-3 of one session, 494 frames, a |
| K104 | 4.31 | ms | median | pack | measured | bd_violet20s.mkv, nvenc sink, rounds 2-3 of one session, 494 frames, a |
| K105 | 4.4 | ms | median | pack | measured | bd_violet20s.mkv, nvenc sink, rounds 2-3 of one session, 494 frames, a |
| PK001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, per-frame tobytes vs pinned ri |
| PK002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, per-frame tobytes vs pinned ri |
| PK003 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, per-frame tobytes vs pinned ri |
| PK004 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, per-frame tobytes vs pinned ri |
| R001 | -0.06 | ms | median |  | derived | bd_violet20s.mkv, null sink, rounds 2-3 of one session, 494 frames, ar |
| R002 | -0.04 | ms | median |  | derived | bd_violet20s.mkv, null sink, rounds 2-3 of one session, 494 frames, ar |
| R101 | 0.07 | ms | median |  | derived | bd_violet20s.mkv, nvenc sink, rounds 2-3 of one session, 494 frames, a |
| R102 | 0.09 | ms | median |  | derived | bd_violet20s.mkv, nvenc sink, rounds 2-3 of one session, 494 frames, a |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-pipeline-ve.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.00644 | % | single | share | measured | ve60.raw 1920x1080, int8 chain vs fp16 model, 2x-Futsuu-Anime(1).pth |
| R002 | 12 | levels | max | peak | measured | ve60.raw 1920x1080, int8 chain vs fp16 model, 2x-Futsuu-Anime(1).pth |
| R003 | 53.94 | ms | mean | engine_time | measured | 16 int8 hops at 1920x1080 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-price-predictor.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PR001 | 1.01423e-05 | levels | single |  | measured | realesr-animevideov3(1).pth, three held-out frames |
| PR002 | 5.69096e-06 | levels | single |  | measured | realesr-animevideov3(1).pth, three held-out frames |
| PR003 | 4.46521e-06 | levels | single |  | measured | realesr-animevideov3(1).pth, three held-out frames |
| PR004 | 9.27726e-06 | levels | single |  | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames |
| PR005 | 5.42417e-06 | levels | single |  | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames |
| PR006 | 4.24072e-06 | levels | single |  | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames |
| PR007 | 9.15437e-06 | levels | single |  | measured | 2x-Futsuu-Anime(1).pth, three held-out frames |
| PR008 | 5.06644e-06 | levels | single |  | measured | 2x-Futsuu-Anime(1).pth, three held-out frames |
| PR009 | 3.88132e-06 | levels | single |  | measured | 2x-Futsuu-Anime(1).pth, three held-out frames |
| PR010 | 1 | count | single | agreement | measured | the three models run |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-probe-cost.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 29.301 | s | max | frame_time | measured | /tmp/opencode/bd_violet20s.mkv, probe cost, calibration only (decode + |
| R002 | 62.669 | s | max | frame_time | measured | /tmp/opencode/bd_violet20s.mkv, probe cost, calibration + certificate  |
| R003 | 33.368 | s | max |  | derived | /tmp/opencode/bd_violet20s.mkv, probe cost, calibration + certificate  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-scales-bd.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| I01 | 0.0651042 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |
| I02 | 0.00161555 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |
| I03 | 0.374602 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |
| I04 | 0.024607 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |
| I05 | 0.00186873 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |
| I06 | 0.386261 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |
| I07 | 0.0136237 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |
| I08 | 0.00118152 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |
| I09 | 0.307991 | % | worst_of |  | measured | bd_violet20s.mkv, int8 simulation against the fp16 reference |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-smoothing.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| S11 | 0.000229 | % | worst_of |  | measured | bd_violet20s frames 29,44,274,400 (held out of the 24 calibration fram |
| S12 | 9.87 | levels | worst_of |  | measured | bd_violet20s frames 29,44,274,400 (held out of the 24 calibration fram |
| S21 | 1.42415 | % | worst_of |  | measured | bd_violet20s frames 29,44,274,400 (held out of the 24 calibration fram |
| S22 | 29.07 | levels | worst_of |  | measured | bd_violet20s frames 29,44,274,400 (held out of the 24 calibration fram |
| S31 | 0.129762 | % | worst_of |  | measured | bd_violet20s frames 29,44,274,400 (held out of the 24 calibration fram |
| S32 | 19.3 | levels | worst_of |  | measured | bd_violet20s frames 29,44,274,400 (held out of the 24 calibration fram |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-startup-split2.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| BB001 | 0.041 | s | single |  | measured | one body build per process, Futsuu at 1920x1080, 8 calibration frames |
| BB002 | 0.275 | s | single |  | measured | one body build per process, Futsuu at 1920x1080, 8 calibration frames |
| BB003 | 0.0267 | s | single |  | measured | one body build per process, Futsuu at 1920x1080, 8 calibration frames |
| BB004 | 2.531 | s | single |  | measured | one body build per process, Futsuu at 1920x1080, 8 calibration frames |
| CP005 | 0.000566647 | % | worst_of |  | measured | BD Violet, 494 frames, ffv1 lossless |
| CP006 | 0 | % | worst_of |  | measured | BD Violet, 494 frames, ffv1 lossless |
| CP007 | 0.000566647 | % | worst_of |  | measured | BD Violet, 494 frames, ffv1 lossless |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-sub8-codes.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| S001 | 2.38485 | % | single | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| S002 | 2.39159 | % | single | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| S003 | 2.71431 | % | single | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| S004 | 1.09253 | % | single | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| S005 | 2.71431 | % | worst_of | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| S006 | 77.4 | levels | max | peak | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| S007 | 3.03557 | % | worst_of | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| S008 | 0.01536 | % | worst_of | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tactics.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 67.67 | ms | median | frame_time | measured | int8 plan as-built: 1920x1080, one process, no encoder |
| R002 | 79.2 | TOPS | median | per_conv_rate | measured | per-conv rate, as-built |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tail-csc.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| JC001 | 52.39 | ms | median | frame_time | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC002 | 33.63 | ms | median | frame_time | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC003 | 31.47 | ms | median | frame_time | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC004 | 1.66476 | x | median |  | derived | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC005 | 1.55784 | x | median |  | derived | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC006 | 1.06864 | x | median |  | derived | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC007 | 1 | ms | median | frame_time | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC008 | 4.37 | ms | median | frame_time | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC009 | 1 | ms | median | frame_time | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC010 | 2.06 | ms | median | frame_time | measured | bd_violet20s.mkv, null sink, rounds 2-3 of one session, arms interleav |
| JC011 | 52.59 | ms | median | frame_time | measured | bd_violet20s.mkv, hevc_nvenc sink, rounds 2-3 of one session, arms int |
| JC012 | 31.54 | ms | median | frame_time | measured | bd_violet20s.mkv, hevc_nvenc sink, rounds 2-3 of one session, arms int |
| JC013 | 1.66741 | x | median |  | derived | bd_violet20s.mkv, hevc_nvenc sink, rounds 2-3 of one session, arms int |
| N001 | 5.123 | ms | median |  | measured | bd_violet20s.mkv frame 169, the tail plus the colour conversion to yuv |
| N002 | 0.869 | ms | median |  | measured | bd_violet20s.mkv frame 169, the tail plus the colour conversion to yuv |
| N003 | 1 | levels | max | payload_delta | measured | bd_violet20s.mkv frame 169, the tail plus the colour conversion to yuv |
| TC001 | 0 | % | worst_of |  | measured | tail CSC in yuv |
| TC002 | 0 | count | single |  | measured | tail CSC in yuv |
| TC003 | 0.520996 | levels | max |  | measured | tail CSC in yuv |
| TC004 | 6 | levels | max |  | measured | tail CSC in yuv |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tail-hop-pair.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| TF001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, cuDNN fp16 tail vs one int8 ta |
| TF002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, cuDNN fp16 tail vs one int8 ta |
| TF003 | 0.482666 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, cuDNN fp16 tail vs one int8 ta |
| TF004 | 6 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, cuDNN fp16 tail vs one int8 ta |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tail-hop.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| A001 | 0.00113 | % | single | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| A002 | 0.00113 | % | single | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| A003 | 0.00147 | % | single | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| A004 | 0.00063 | % | single | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| A005 | 0.00147 | % | worst_of | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| A006 | 13.0115 | levels | max | peak | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| A007 | 0.00129 | % | worst_of | share | measured | bd_violet20s.mkv frames [29, 44, 274, 400] (held out: calibrated on [2 |
| B001 | 4.444 | ms | median | tail_time | measured | bd_violet20s.mkv frame 169, int8 tail kernel against the shipped two-s |
| B002 | 1.839 | ms | median | tail_time | measured | bd_violet20s.mkv frame 169, int8 tail kernel against the shipped two-s |
| B003 | 2.556 | ms | median | tail_time | measured | bd_violet20s.mkv frame 169, int8 tail kernel against the shipped two-s |
| B004 | 0.974 | ms | median | tail_time | measured | bd_violet20s.mkv frame 169, int8 tail kernel against the shipped two-s |
| C001 | 45.87 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, RVE_TAIL_INT8 0 vs 1 al |
| C002 | 42.71 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, RVE_TAIL_INT8 0 vs 1 al |
| C003 | 5.66 | ms | median | tail_total | measured | bd_violet20s.mkv, 494-frame render, null sink, RVE_TAIL_INT8 0 vs 1 al |
| C004 | 2.56 | ms | median | tail_total | measured | bd_violet20s.mkv, 494-frame render, null sink, RVE_TAIL_INT8 0 vs 1 al |
| R001 | -3.47 | ms | median |  | derived | bd_violet20s.mkv frame 169, int8 tail kernel against the shipped two-s |
| R002 | -3.16 | ms | median |  | derived | bd_violet20s.mkv, 494-frame render, null sink, RVE_TAIL_INT8 0 vs 1 al |
| R003 | -3.1 | ms | median |  | derived | bd_violet20s.mkv, 494-frame render, null sink, RVE_TAIL_INT8 0 vs 1 al |
| TF001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, cuDNN fp16 tail vs one int8 ta |
| TF002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, cuDNN fp16 tail vs one int8 ta |
| TF003 | 0.482666 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, cuDNN fp16 tail vs one int8 ta |
| TF004 | 6 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, cuDNN fp16 tail vs one int8 ta |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tail-layout-ratio.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| W001 | 53.49 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 1: one draw, n=1 |
| W002 | 58.53 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 2: one draw, n=1 |
| W003 | 53.91 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 3: one draw, n=1 |
| W004 | 45.03 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 1: one draw, n=1 |
| W005 | 46.62 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 2: one draw, n=1 |
| W006 | 44.78 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 3: one draw, n=1 |
| W007 | 56.22 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W008 | 45.7 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W009 | 1.2302 | x | median |  | derived | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W010 | 1.25547 | x | single |  | derived | bd_csm_same, fp16, null sink, round 2: one draw, n=1 |
| W011 | 1.20389 | x | single |  | derived | bd_csm_same, fp16, null sink, round 3: one draw, n=1 |
| W012 | 4.85 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W013 | 1.6 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W014 | 28.65 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W015 | 7.3 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W016 | 42.4 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W017 | 58.71 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 1: one draw, n=1 |
| W018 | 58.69 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W019 | 58.38 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W020 | 45.41 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 1: one draw, n=1 |
| W021 | 46.34 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 2: one draw, n=1 |
| W022 | 49.57 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 3: one draw, n=1 |
| W023 | 58.53 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W024 | 47.95 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W025 | 1.22065 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W026 | 1.26651 | x | single |  | derived | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W027 | 1.17773 | x | single |  | derived | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W028 | 4.6 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W029 | 1.6 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W030 | 29.15 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W031 | 5.65 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W032 | 41 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tail-layout.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| P001 | 0 | % | worst_of |  | measured | tail layout NHWC vs NCHW, post-fix, lossless |
| P002 | 0 | count | single |  | measured | tail layout NHWC vs NCHW, post-fix, lossless |
| P003 | 0 | levels | max |  | measured | tail layout NHWC vs NCHW, post-fix, lossless |
| P004 | 0 | levels | max |  | measured | tail layout NHWC vs NCHW, post-fix, lossless |
| T001 | 8.62 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T002 | 1.62 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T003 | 5.42 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T004 | 0.39 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T005 | 1.19 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T006 | 8.6 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T007 | 7.74 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T008 | 1.61 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T009 | 4.8 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T010 | 0.4 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T011 | 0.94 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T012 | 7.7 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T013 | 7.82 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T014 | 1.63 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T015 | 4.87 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T016 | 0.39 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T017 | 0.93 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T018 | 7.8 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T019 | 5.9 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T020 | 1.58 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T021 | 2.29 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T022 | 1.05 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T023 | 0.98 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T024 | 5.9 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T025 | 5.86 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T026 | 1.59 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T027 | 2.33 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T028 | 0.78 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T029 | 1.15 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T030 | 5.9 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T031 | 5.69 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T032 | 1.58 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T033 | 2.43 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T034 | 0.79 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T035 | 0.9 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T036 | 5.7 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T037 | 7.81 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T038 | 1.61 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T039 | 4.87 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T040 | 0.4 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T041 | 0.93 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T042 | 7.8 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T043 | 11.28 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T044 | 2.81 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T045 | 7.15 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T046 | 0.4 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T047 | 0.92 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T048 | 11.3 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T049 | 7.83 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T050 | 1.6 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T051 | 4.84 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T052 | 0.4 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T053 | 1 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T054 | 7.8 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T055 | 6.08 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T056 | 1.58 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T057 | 2.33 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T058 | 0.82 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T059 | 1.36 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T060 | 6.1 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T061 | 5.66 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T062 | 1.57 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T063 | 2.4 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T064 | 0.8 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T065 | 0.89 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T066 | 5.7 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T067 | 6.31 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T068 | 1.6 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T069 | 2.36 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T070 | 0.8 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T071 | 1.55 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T072 | 6.3 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| W001 | 53.49 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 1: one draw, n=1 |
| W002 | 58.53 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 2: one draw, n=1 |
| W003 | 53.91 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 3: one draw, n=1 |
| W004 | 45.03 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 1: one draw, n=1 |
| W005 | 46.62 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 2: one draw, n=1 |
| W006 | 44.78 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 3: one draw, n=1 |
| W007 | 56.22 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W008 | 45.7 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W009 | 1.2302 | x | median |  | derived | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W010 | 1.25547 | x | single |  | derived | bd_csm_same, fp16, null sink, round 2: one draw, n=1 |
| W011 | 1.20389 | x | single |  | derived | bd_csm_same, fp16, null sink, round 3: one draw, n=1 |
| W012 | 4.85 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W013 | 1.6 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W014 | 28.65 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W015 | 7.3 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W016 | 42.4 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W017 | 58.71 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 1: one draw, n=1 |
| W018 | 58.69 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W019 | 58.38 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W020 | 45.41 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 1: one draw, n=1 |
| W021 | 46.34 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 2: one draw, n=1 |
| W022 | 49.57 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 3: one draw, n=1 |
| W023 | 58.53 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W024 | 47.95 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W025 | 1.22065 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W026 | 1.26651 | x | single |  | derived | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W027 | 1.17773 | x | single |  | derived | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W028 | 4.6 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W029 | 1.6 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W030 | 29.15 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W031 | 5.65 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W032 | 41 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tail-shuffle-pair.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| SJ001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, shuffle+residual separate vs f |
| SJ002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, shuffle+residual separate vs f |
| SJ003 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, shuffle+residual separate vs f |
| SJ004 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, shuffle+residual separate vs f |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tail-shuffle.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| Q001 | 2.704 | ms | median | tail_time | measured | bd_violet20s.mkv frame 169, tail conv + shuffle + residual at 1080p -> |
| Q002 | 0.993 | ms | median | tail_time | measured | bd_violet20s.mkv frame 169, tail conv + shuffle + residual at 1080p -> |
| Q003 | 0.883 | ms | median | tail_time | measured | bd_violet20s.mkv frame 169, tail conv + shuffle + residual at 1080p -> |
| Q004 | 0 | count | single | identity | measured | bd_violet20s.mkv frame 169, tail conv + shuffle + residual at 1080p -> |
| Q005 | 39.35 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, shuffle folded vs separ |
| Q006 | 38.55 | ms | median | frame_time | measured | bd_violet20s.mkv, 494-frame render, null sink, shuffle folded vs separ |
| R001 | -1.821 | ms | median |  | derived | bd_violet20s.mkv frame 169, tail conv + shuffle + residual at 1080p -> |
| R002 | -0.8 | ms | median |  | derived | bd_violet20s.mkv, 494-frame render, null sink, shuffle folded vs separ |
| SJ001 | 0 | % | worst_of |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, shuffle+residual separate vs f |
| SJ002 | 0 | count | single |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, shuffle+residual separate vs f |
| SJ003 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, shuffle+residual separate vs f |
| SJ004 | 0 | levels | max |  | measured | bd_violet20s.mkv, 494 frames, int8 fit, shuffle+residual separate vs f |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-tail-split.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| T001 | 10.36 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T002 | 1.62 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T003 | 5.99 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T004 | 0.39 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T005 | 2.36 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T006 | 10.4 | ms | single | frame_time | measured | bd_csm_same20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T007 | 7.77 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T008 | 1.58 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T009 | 4.86 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T010 | 0.4 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T011 | 0.93 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |
| T012 | 7.8 | ms | single | frame_time | measured | bd_violet20s20s.mkv, int8 body, reuse off, last 8 frames of one run |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-triton-warm.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| TW001 | 8.64 | s | single |  | measured | one cold backend process each, same clip and model |
| TW002 | 6.34 | s | single |  | measured | one cold backend process each, same clip and model |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-ultra.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| AB001 | 31.86 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |
| AB002 | 18.78 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |
| AB003 | 1.69649 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |
| SU001 | 0.0146123 | % | worst_of |  | measured | sudo-UltraCompact eight-hop int8 K=2 vs the fp16 engine |
| SU002 | 0 | count | single |  | measured | sudo-UltraCompact eight-hop int8 K=2 vs the fp16 engine |
| SU003 | 3.23413 | levels | max |  | measured | sudo-UltraCompact eight-hop int8 K=2 vs the fp16 engine |
| SU004 | 41 | levels | max |  | measured | sudo-UltraCompact eight-hop int8 K=2 vs the fp16 engine |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-wall-2026-12-07.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| AB001 | 60.89 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |
| AB002 | 36.28 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |
| AB003 | 1.67833 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session, arms interleaved |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-wall-ab.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| RU053 | 1.649 | x | median |  | measured | the 205 frames of the w1040 cut rendered by the app, reuse off |
| RU054 | 1.654 | x | median |  | measured | the 205 frames of the w1040 cut rendered by the app, reuse off |
| RU055 | 1.137 | x | median |  | measured | the 205 frames of the w1040 cut rendered by the app, reuse off |
| RU056 | 0.934 | x | median |  | measured | the 201 frames of the w960 cut rendered by the app, reuse off |
| RU057 | 0.00048 | % | max |  | measured | the 205 frames of the w1040 cut, fp16 arm against int8 arm |
| RU058 | 0.3471 | % | max |  | measured | the 205 frames of the w1040 cut, fp16 arm against int8 arm |
| RU059 | 0.08491 | % | max |  | measured | the 201 frames of the w960 cut, fp16 arm against int8 arm |
| RU060 | 0.09176 | % | max |  | measured | the 201 frames of the w960 cut, fp16 arm against int8 arm |
| W001 | 57.68 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 1: one draw, n=1 |
| W002 | 58.26 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 2: one draw, n=1 |
| W003 | 52.81 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 3: one draw, n=1 |
| W004 | 53.94 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 1: one draw, n=1 |
| W005 | 51.57 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 2: one draw, n=1 |
| W006 | 47.7 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 3: one draw, n=1 |
| W007 | 55.53 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W008 | 49.64 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W009 | 1.11865 | x | median |  | derived | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W010 | 1.12973 | x | single |  | derived | bd_csm_same, fp16, null sink, round 2: one draw, n=1 |
| W011 | 1.10713 | x | single |  | derived | bd_csm_same, fp16, null sink, round 3: one draw, n=1 |
| W012 | 5.2 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W013 | 1.55 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W014 | 25.8 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W015 | 8.75 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W016 | 41.3 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W017 | 53.73 | ms | single | frame_time | measured | bd_csm_same, fp16, nvenc sink, round 1: one draw, n=1 |
| W018 | 55.49 | ms | single | frame_time | measured | bd_csm_same, fp16, nvenc sink, round 2: one draw, n=1 |
| W019 | 55.45 | ms | single | frame_time | measured | bd_csm_same, fp16, nvenc sink, round 3: one draw, n=1 |
| W020 | 49.02 | ms | single | frame_time | measured | bd_csm_same, int8, nvenc sink, round 1: one draw, n=1 |
| W021 | 48.94 | ms | single | frame_time | measured | bd_csm_same, int8, nvenc sink, round 2: one draw, n=1 |
| W022 | 49.04 | ms | single | frame_time | measured | bd_csm_same, int8, nvenc sink, round 3: one draw, n=1 |
| W023 | 55.47 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W024 | 48.99 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W025 | 1.13227 | x | median |  | derived | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W026 | 1.13384 | x | single |  | derived | bd_csm_same, fp16, nvenc sink, round 2: one draw, n=1 |
| W027 | 1.13071 | x | single |  | derived | bd_csm_same, fp16, nvenc sink, round 3: one draw, n=1 |
| W028 | 5 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W029 | 2.05 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W030 | 27.15 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W031 | 8.45 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W032 | 42.6 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W033 | 54.36 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 1: one draw, n=1 |
| W034 | 57.67 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W035 | 57.8 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W036 | 47.71 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 1: one draw, n=1 |
| W037 | 50.29 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 2: one draw, n=1 |
| W038 | 50.93 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 3: one draw, n=1 |
| W039 | 57.73 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W040 | 50.61 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W041 | 1.14068 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W042 | 1.14675 | x | single |  | derived | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W043 | 1.13489 | x | single |  | derived | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W044 | 4.65 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W045 | 1.6 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W046 | 26.95 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W047 | 8.8 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W048 | 42 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W049 | 54.78 | ms | single | frame_time | measured | bd_violet20s, fp16, nvenc sink, round 1: one draw, n=1 |
| W050 | 54.91 | ms | single | frame_time | measured | bd_violet20s, fp16, nvenc sink, round 2: one draw, n=1 |
| W051 | 55.91 | ms | single | frame_time | measured | bd_violet20s, fp16, nvenc sink, round 3: one draw, n=1 |
| W052 | 48.16 | ms | single | frame_time | measured | bd_violet20s, int8, nvenc sink, round 1: one draw, n=1 |
| W053 | 48.85 | ms | single | frame_time | measured | bd_violet20s, int8, nvenc sink, round 2: one draw, n=1 |
| W054 | 53 | ms | single | frame_time | measured | bd_violet20s, int8, nvenc sink, round 3: one draw, n=1 |
| W055 | 55.41 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W056 | 50.92 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W057 | 1.08818 | x | median |  | derived | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W058 | 1.12405 | x | single |  | derived | bd_violet20s, fp16, nvenc sink, round 2: one draw, n=1 |
| W059 | 1.05491 | x | single |  | derived | bd_violet20s, fp16, nvenc sink, round 3: one draw, n=1 |
| W060 | 5.3 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W061 | 1.85 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W062 | 26.1 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W063 | 8.15 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W064 | 41.35 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-wall-defaults.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| W001 | 52.16 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 2: one draw, n=1 |
| W002 | 52.18 | ms | single | frame_time | measured | bd_csm_same, fp16, null sink, round 3: one draw, n=1 |
| W003 | 35.37 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 1: one draw, n=1 |
| W004 | 35.27 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 2: one draw, n=1 |
| W005 | 35.17 | ms | single | frame_time | measured | bd_csm_same, int8, null sink, round 3: one draw, n=1 |
| W006 | 52.17 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W007 | 35.22 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W008 | 1.48126 | x | median |  | derived | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W009 | 1.47888 | x | single |  | derived | bd_csm_same, fp16, null sink, round 2: one draw, n=1 |
| W010 | 1.48365 | x | single |  | derived | bd_csm_same, fp16, null sink, round 3: one draw, n=1 |
| W011 | 0.7 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W012 | 0 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W013 | 25.35 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W014 | 2.6 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W015 | 28.55 | ms | median | frame_time | measured | bd_csm_same, null sink, rounds 2-3 of one session (round 1 dropped: th |
| W016 | 56.96 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 1: one draw, n=1 |
| W017 | 58.71 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W018 | 53.27 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W019 | 40.46 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 1: one draw, n=1 |
| W020 | 41.02 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 2: one draw, n=1 |
| W021 | 39 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 3: one draw, n=1 |
| W022 | 55.99 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W023 | 40.01 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W024 | 1.3994 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W025 | 1.43125 | x | single |  | derived | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W026 | 1.3659 | x | single |  | derived | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W027 | 0.7 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W028 | 0 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W029 | 31.35 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W030 | 2.5 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W031 | 34.55 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W101 | 52.19 | ms | single | frame_time | measured | bd_csm_same, fp16, nvenc sink, round 1: one draw, n=1 |
| W102 | 52.18 | ms | single | frame_time | measured | bd_csm_same, fp16, nvenc sink, round 2: one draw, n=1 |
| W103 | 52.22 | ms | single | frame_time | measured | bd_csm_same, fp16, nvenc sink, round 3: one draw, n=1 |
| W104 | 34.65 | ms | single | frame_time | measured | bd_csm_same, int8, nvenc sink, round 1: one draw, n=1 |
| W105 | 34.66 | ms | single | frame_time | measured | bd_csm_same, int8, nvenc sink, round 2: one draw, n=1 |
| W106 | 34.64 | ms | single | frame_time | measured | bd_csm_same, int8, nvenc sink, round 3: one draw, n=1 |
| W107 | 52.2 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W108 | 34.65 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W109 | 1.50649 | x | median |  | derived | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W110 | 1.50548 | x | single |  | derived | bd_csm_same, fp16, nvenc sink, round 2: one draw, n=1 |
| W111 | 1.50751 | x | single |  | derived | bd_csm_same, fp16, nvenc sink, round 3: one draw, n=1 |
| W112 | 0.6 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W113 | 0 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W114 | 26.15 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W115 | 1 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W116 | 27.85 | ms | median | frame_time | measured | bd_csm_same, nvenc sink, rounds 2-3 of one session (round 1 dropped: t |
| W117 | 51.87 | ms | single | frame_time | measured | bd_violet20s, fp16, nvenc sink, round 1: one draw, n=1 |
| W118 | 52.12 | ms | single | frame_time | measured | bd_violet20s, fp16, nvenc sink, round 2: one draw, n=1 |
| W119 | 52.19 | ms | single | frame_time | measured | bd_violet20s, fp16, nvenc sink, round 3: one draw, n=1 |
| W120 | 34.46 | ms | single | frame_time | measured | bd_violet20s, int8, nvenc sink, round 1: one draw, n=1 |
| W121 | 34.49 | ms | single | frame_time | measured | bd_violet20s, int8, nvenc sink, round 2: one draw, n=1 |
| W122 | 34.56 | ms | single | frame_time | measured | bd_violet20s, int8, nvenc sink, round 3: one draw, n=1 |
| W123 | 52.16 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W124 | 34.53 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W125 | 1.51057 | x | median |  | derived | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W126 | 1.51116 | x | single |  | derived | bd_violet20s, fp16, nvenc sink, round 2: one draw, n=1 |
| W127 | 1.51013 | x | single |  | derived | bd_violet20s, fp16, nvenc sink, round 3: one draw, n=1 |
| W128 | 0.6 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W129 | 0 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W130 | 25.5 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W131 | 1 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |
| W132 | 27.15 | ms | median | frame_time | measured | bd_violet20s, nvenc sink, rounds 2-3 of one session (round 1 dropped:  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-wall-final.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| W001 | 51.81 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 1: one draw, n=1 |
| W002 | 52.09 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W003 | 52.17 | ms | single | frame_time | measured | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W004 | 33.53 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 1: one draw, n=1 |
| W005 | 33.6 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 2: one draw, n=1 |
| W006 | 33.58 | ms | single | frame_time | measured | bd_violet20s, int8, null sink, round 3: one draw, n=1 |
| W007 | 52.13 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W008 | 33.59 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W009 | 1.55195 | x | median |  | derived | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W010 | 1.5503 | x | single |  | derived | bd_violet20s, fp16, null sink, round 2: one draw, n=1 |
| W011 | 1.5536 | x | single |  | derived | bd_violet20s, fp16, null sink, round 3: one draw, n=1 |
| W012 | 0.6 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W013 | 0 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W014 | 25 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W015 | 1.05 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |
| W016 | 26.65 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 2-3 of one session (round 1 dropped: t |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-width.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| WX001 | 0.0001 | % | worst_of | gross_error_share | measured | Archivist_AntiLines.pth, three held-out frames, worst of the three |
| WX002 | 27.14 | ms | median | body_time | measured | Archivist_AntiLines.pth, interleaved rounds, medians of rounds 2+ |
| WX003 | 0 | % | worst_of | gross_error_share | measured | Archivist_Soft.pth, three held-out frames, worst of the three |
| WX004 | 27.26 | ms | median | body_time | measured | Archivist_Soft.pth, interleaved rounds, medians of rounds 2+ |
| WX005 | 0 | % | worst_of | gross_error_share | measured | Archivist_RGB.pth, three held-out frames, worst of the three |
| WX006 | 27.32 | ms | median | body_time | measured | Archivist_RGB.pth, interleaved rounds, medians of rounds 2+ |
| WX007 | 0.00039 | % | worst_of | gross_error_share | measured | Archivist_Medium.pth, three held-out frames, worst of the three |
| WX008 | 27.28 | ms | median | body_time | measured | Archivist_Medium.pth, interleaved rounds, medians of rounds 2+ |
| WX009 | 0 | % | worst_of | gross_error_share | measured | Archivist_Rough.pth, three held-out frames, worst of the three |
| WX010 | 27.28 | ms | median | body_time | measured | Archivist_Rough.pth, interleaved rounds, medians of rounds 2+ |
| WX011 | 0 | % | worst_of | gross_error_share | measured | 1x-RGB-max-Denoise.pth, three held-out frames, worst of the three |
| WX012 | 11.8 | ms | median | body_time | measured | 1x-RGB-max-Denoise.pth, interleaved rounds, medians of rounds 2+ |
| WX013 | 0 | % | worst_of | gross_error_share | measured | 1x-RGB-max-Denoise-lite.pth, three held-out frames, worst of the three |
| WX014 | 11.81 | ms | median | body_time | measured | 1x-RGB-max-Denoise-lite.pth, interleaved rounds, medians of rounds 2+ |
| WX015 | 0 | % | worst_of | gross_error_share | measured | 1x-WB-Denoise.pth, three held-out frames, worst of the three |
| WX016 | 11.8 | ms | median | body_time | measured | 1x-WB-Denoise.pth, interleaved rounds, medians of rounds 2+ |
| WX017 | 0 | % | worst_of | gross_error_share | measured | 2x-DigitalFlim-SuperUltraCompact.pth, three held-out frames, worst of  |
| WX018 | 6.22 | ms | median | body_time | measured | 2x-DigitalFlim-SuperUltraCompact.pth, interleaved rounds, medians of r |
| WX019 | 0 | % | worst_of | gross_error_share | measured | 1x-HurrDeblur-SuperUltraCompact(1).pth, three held-out frames, worst o |
| WX020 | 6.3 | ms | median | body_time | measured | 1x-HurrDeblur-SuperUltraCompact(1).pth, interleaved rounds, medians of |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/int8-window.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 47.81 | ms | mean | frame_time | measured | whole model window at 1920x1080, int8 body, no gate, no encoder |
| R002 | 36.19 | ms | mean | frame_time | measured | whole model window at 1920x1080, int8 body, no gate, no encoder |
| R003 | 48.94 | ms | mean | frame_time | measured | whole model window at 1920x1080, no gate, no encoder |
| R004 | 0.09169 | % | worst_of | share | measured | 4 frames, 1920x1080, int8 epilogue chain vs fp16, calibration on frame |
| R005 | 55 | levels | max | peak | measured | 4 frames, 1920x1080, int8 epilogue chain vs fp16, calibration on frame |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/model-fit.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| MF001 | 0.05998 | % | worst_of | gross_error_share | measured | 2x-anifilm-compact.pth, three held-out frames, worst of the three |
| MF002 | 204.002 | ms | median | body_time | measured | 2x-anifilm-compact.pth, interleaved rounds, medians of rounds 2+ |
| MF003 | 27.365 | ms | median | body_time | measured | 2x-anifilm-compact.pth, interleaved rounds, medians of rounds 2+ |
| MF004 | 7.45485 | x | median |  | derived | 2x-anifilm-compact.pth, interleaved rounds, medians of rounds 2+ |
| MF005 | 8e-05 | % | worst_of | gross_error_share | measured | 2x-AniScale.pth, three held-out frames, worst of the three |
| MF006 | 203.8 | ms | median | body_time | measured | 2x-AniScale.pth, interleaved rounds, medians of rounds 2+ |
| MF007 | 27.313 | ms | median | body_time | measured | 2x-AniScale.pth, interleaved rounds, medians of rounds 2+ |
| MF008 | 7.46165 | x | median |  | derived | 2x-AniScale.pth, interleaved rounds, medians of rounds 2+ |
| MF009 | 0.00117 | % | worst_of | gross_error_share | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, three held-out frames, worst o |
| MF010 | 203.794 | ms | median | body_time | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, interleaved rounds, medians of |
| MF011 | 27.457 | ms | median | body_time | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, interleaved rounds, medians of |
| MF012 | 7.4223 | x | median |  | derived | 2x-Bubble-AnimeScale-Compact-v1(3).pth, interleaved rounds, medians of |
| MF013 | 0.01136 | % | worst_of | gross_error_share | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, worst of the three |
| MF014 | 203.666 | ms | median | body_time | measured | 2x-Futsuu-Anime(1).pth, interleaved rounds, medians of rounds 2+ |
| MF015 | 27.324 | ms | median | body_time | measured | 2x-Futsuu-Anime(1).pth, interleaved rounds, medians of rounds 2+ |
| MF016 | 7.45374 | x | median |  | derived | 2x-Futsuu-Anime(1).pth, interleaved rounds, medians of rounds 2+ |
| MF017 | 0.01098 | % | worst_of | gross_error_share | measured | 2x-LD-Anime-Compact.pth, three held-out frames, worst of the three |
| MF018 | 203.784 | ms | median | body_time | measured | 2x-LD-Anime-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF019 | 27.237 | ms | median | body_time | measured | 2x-LD-Anime-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF020 | 7.48188 | x | median |  | derived | 2x-LD-Anime-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF021 | 0.06497 | % | worst_of | gross_error_share | measured | 2x.StarSample.V1.0(2).pth, three held-out frames, worst of the three |
| MF022 | 203.794 | ms | median | body_time | measured | 2x.StarSample.V1.0(2).pth, interleaved rounds, medians of rounds 2+ |
| MF023 | 26.938 | ms | median | body_time | measured | 2x.StarSample.V1.0(2).pth, interleaved rounds, medians of rounds 2+ |
| MF024 | 7.5653 | x | median |  | derived | 2x.StarSample.V1.0(2).pth, interleaved rounds, medians of rounds 2+ |
| MF025 | 0.30206 | % | worst_of | gross_error_share | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames, worst of the three |
| MF026 | 203.768 | ms | median | body_time | measured | 2x_Ani4K_Compact_35000.pth, interleaved rounds, medians of rounds 2+ |
| MF027 | 27.377 | ms | median | body_time | measured | 2x_Ani4K_Compact_35000.pth, interleaved rounds, medians of rounds 2+ |
| MF028 | 7.44304 | x | median |  | derived | 2x_Ani4K_Compact_35000.pth, interleaved rounds, medians of rounds 2+ |
| MF029 | 0.09822 | % | worst_of | gross_error_share | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, three held-out frames, worst of t |
| MF030 | 203.77 | ms | median | body_time | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, interleaved rounds, medians of ro |
| MF031 | 27.104 | ms | median | body_time | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, interleaved rounds, medians of ro |
| MF032 | 7.51808 | x | median |  | derived | 2x_AniSD_AC_G6i2a_Compact_72500.pth, interleaved rounds, medians of ro |
| MF033 | 0.87628 | % | worst_of | gross_error_share | measured | 2x_GarfieldJr_net_g_51000.pth, three held-out frames, worst of the thr |
| MF034 | 203.612 | ms | median | body_time | measured | 2x_GarfieldJr_net_g_51000.pth, interleaved rounds, medians of rounds 2 |
| MF035 | 27.398 | ms | median | body_time | measured | 2x_GarfieldJr_net_g_51000.pth, interleaved rounds, medians of rounds 2 |
| MF036 | 7.43164 | x | median |  | derived | 2x_GarfieldJr_net_g_51000.pth, interleaved rounds, medians of rounds 2 |
| MF037 | 0.01558 | % | worst_of | gross_error_share | measured | 2xGT-v2-evA-01.pth, three held-out frames, worst of the three |
| MF038 | 203.805 | ms | median | body_time | measured | 2xGT-v2-evA-01.pth, interleaved rounds, medians of rounds 2+ |
| MF039 | 27.416 | ms | median | body_time | measured | 2xGT-v2-evA-01.pth, interleaved rounds, medians of rounds 2+ |
| MF040 | 7.4338 | x | median |  | derived | 2xGT-v2-evA-01.pth, interleaved rounds, medians of rounds 2+ |
| MF041 | 1e-05 | % | worst_of | gross_error_share | measured | 2xHFA2k_compact_multijpg(1).pth, three held-out frames, worst of the t |
| MF042 | 203.763 | ms | median | body_time | measured | 2xHFA2k_compact_multijpg(1).pth, interleaved rounds, medians of rounds |
| MF043 | 27.587 | ms | median | body_time | measured | 2xHFA2k_compact_multijpg(1).pth, interleaved rounds, medians of rounds |
| MF044 | 7.3862 | x | median |  | derived | 2xHFA2k_compact_multijpg(1).pth, interleaved rounds, medians of rounds |
| MF045 | 0.07609 | % | worst_of | gross_error_share | measured | 2xHFA2k_LUDVAE_compact(2).pth, three held-out frames, worst of the thr |
| MF046 | 203.781 | ms | median | body_time | measured | 2xHFA2k_LUDVAE_compact(2).pth, interleaved rounds, medians of rounds 2 |
| MF047 | 27.735 | ms | median | body_time | measured | 2xHFA2k_LUDVAE_compact(2).pth, interleaved rounds, medians of rounds 2 |
| MF048 | 7.34743 | x | median |  | derived | 2xHFA2k_LUDVAE_compact(2).pth, interleaved rounds, medians of rounds 2 |
| MF049 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2kAVCCompact(1).pth, three held-out frames, worst of the three |
| MF050 | 203.769 | ms | median | body_time | measured | 2xHFA2kAVCCompact(1).pth, interleaved rounds, medians of rounds 2+ |
| MF051 | 28.202 | ms | median | body_time | measured | 2xHFA2kAVCCompact(1).pth, interleaved rounds, medians of rounds 2+ |
| MF052 | 7.22534 | x | median |  | derived | 2xHFA2kAVCCompact(1).pth, interleaved rounds, medians of rounds 2+ |
| MF053 | 0.06643 | % | worst_of | gross_error_share | measured | 2xken-v1-evA-01.pth, three held-out frames, worst of the three |
| MF054 | 203.656 | ms | median | body_time | measured | 2xken-v1-evA-01.pth, interleaved rounds, medians of rounds 2+ |
| MF055 | 27.602 | ms | median | body_time | measured | 2xken-v1-evA-01.pth, interleaved rounds, medians of rounds 2+ |
| MF056 | 7.37831 | x | median |  | derived | 2xken-v1-evA-01.pth, interleaved rounds, medians of rounds 2+ |
| MF057 | 6e-05 | % | worst_of | gross_error_share | measured | WoEiCS_2x(1).pth, three held-out frames, worst of the three |
| MF058 | 203.76 | ms | median | body_time | measured | WoEiCS_2x(1).pth, interleaved rounds, medians of rounds 2+ |
| MF059 | 27.749 | ms | median | body_time | measured | WoEiCS_2x(1).pth, interleaved rounds, medians of rounds 2+ |
| MF060 | 7.34297 | x | median |  | derived | WoEiCS_2x(1).pth, interleaved rounds, medians of rounds 2+ |
| MF061 | 5e-05 | % | worst_of | gross_error_share | measured | 1x-AnimeUndeint-Compact(1).pth, three held-out frames, worst of the th |
| MF062 | 202.045 | ms | median | body_time | measured | 1x-AnimeUndeint-Compact(1).pth, interleaved rounds, medians of rounds  |
| MF063 | 28.174 | ms | median | body_time | measured | 1x-AnimeUndeint-Compact(1).pth, interleaved rounds, medians of rounds  |
| MF064 | 7.17133 | x | median |  | derived | 1x-AnimeUndeint-Compact(1).pth, interleaved rounds, medians of rounds  |
| MF065 | 0.00145 | % | worst_of | gross_error_share | measured | 1x-BleedOut-Compact.pth, three held-out frames, worst of the three |
| MF066 | 202.278 | ms | median | body_time | measured | 1x-BleedOut-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF067 | 28.149 | ms | median | body_time | measured | 1x-BleedOut-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF068 | 7.18598 | x | median |  | derived | 1x-BleedOut-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF069 | 0.09664 | % | worst_of | gross_error_share | measured | 1x-BroadcastToStudio_Compact(1).pth, three held-out frames, worst of t |
| MF070 | 202.287 | ms | median | body_time | measured | 1x-BroadcastToStudio_Compact(1).pth, interleaved rounds, medians of ro |
| MF071 | 27.453 | ms | median | body_time | measured | 1x-BroadcastToStudio_Compact(1).pth, interleaved rounds, medians of ro |
| MF072 | 7.36848 | x | median |  | derived | 1x-BroadcastToStudio_Compact(1).pth, interleaved rounds, medians of ro |
| MF073 | 0 | % | worst_of | gross_error_share | measured | 1x-Dotzilla-Compact.pth, three held-out frames, worst of the three |
| MF074 | 202.307 | ms | median | body_time | measured | 1x-Dotzilla-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF075 | 27.638 | ms | median | body_time | measured | 1x-Dotzilla-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF076 | 7.31989 | x | median |  | derived | 1x-Dotzilla-Compact.pth, interleaved rounds, medians of rounds 2+ |
| MF077 | 1.5394 | % | worst_of | gross_error_share | measured | 1x-Epsilon-one-compact(3).pth, three held-out frames, worst of the thr |
| MF078 | 202.302 | ms | median | body_time | measured | 1x-Epsilon-one-compact(3).pth, interleaved rounds, medians of rounds 2 |
| MF079 | 27.968 | ms | median | body_time | measured | 1x-Epsilon-one-compact(3).pth, interleaved rounds, medians of rounds 2 |
| MF080 | 7.23334 | x | median |  | derived | 1x-Epsilon-one-compact(3).pth, interleaved rounds, medians of rounds 2 |
| MF081 | 0.141 | % | worst_of | gross_error_share | measured | realesr-animevideov3(1).pth, three held-out frames, worst of the three |
| MF082 | 211.642 | ms | median | body_time | measured | realesr-animevideov3(1).pth, interleaved rounds, medians of rounds 2+ |
| MF083 | 38.038 | ms | median | body_time | measured | realesr-animevideov3(1).pth, interleaved rounds, medians of rounds 2+ |
| MF084 | 5.56396 | x | median |  | derived | realesr-animevideov3(1).pth, interleaved rounds, medians of rounds 2+ |
| MF085 | 0.02842 | % | worst_of | gross_error_share | measured | 2x-sudo-UltraCompact(1).pth, three held-out frames, worst of the three |
| MF086 | 107.579 | ms | median | body_time | measured | 2x-sudo-UltraCompact(1).pth, interleaved rounds, medians of rounds 2+ |
| MF087 | 14.422 | ms | median | body_time | measured | 2x-sudo-UltraCompact(1).pth, interleaved rounds, medians of rounds 2+ |
| MF088 | 7.45937 | x | median |  | derived | 2x-sudo-UltraCompact(1).pth, interleaved rounds, medians of rounds 2+ |
| MG089 | 0.01708 | % | worst_of | gross_error_share | measured | 2x-anifilm-compact.pth, three held-out frames, per-channel grid, worst |
| MG090 | 0.00019 | % | worst_of | gross_error_share | measured | 2x-AniScale.pth, three held-out frames, per-channel grid, worst of thr |
| MG091 | 0.0004 | % | worst_of | gross_error_share | measured | 2x-Bubble-AnimeScale-Compact-v1(3).pth, three held-out frames, per-cha |
| MG092 | 0.03094 | % | worst_of | gross_error_share | measured | 2x-Futsuu-Anime(1).pth, three held-out frames, per-channel grid, worst |
| MG093 | 0.00193 | % | worst_of | gross_error_share | measured | 2x-LD-Anime-Compact.pth, three held-out frames, per-channel grid, wors |
| MG094 | 0.00305 | % | worst_of | gross_error_share | measured | 2x.StarSample.V1.0(2).pth, three held-out frames, per-channel grid, wo |
| MG095 | 0.01395 | % | worst_of | gross_error_share | measured | 2x_Ani4K_Compact_35000.pth, three held-out frames, per-channel grid, w |
| MG096 | 0.00211 | % | worst_of | gross_error_share | measured | 2x_AniSD_AC_G6i2a_Compact_72500.pth, three held-out frames, per-channe |
| MG097 | 0.04362 | % | worst_of | gross_error_share | measured | 2x_GarfieldJr_net_g_51000.pth, three held-out frames, per-channel grid |
| MG098 | 0.0075 | % | worst_of | gross_error_share | measured | 2xGT-v2-evA-01.pth, three held-out frames, per-channel grid, worst of  |
| MG099 | 0.00013 | % | worst_of | gross_error_share | measured | 2xHFA2k_compact_multijpg(1).pth, three held-out frames, per-channel gr |
| MG100 | 0.27895 | % | worst_of | gross_error_share | measured | 2xHFA2k_LUDVAE_compact(2).pth, three held-out frames, per-channel grid |
| MG101 | 0 | % | worst_of | gross_error_share | measured | 2xHFA2kAVCCompact(1).pth, three held-out frames, per-channel grid, wor |
| MG102 | 0.17585 | % | worst_of | gross_error_share | measured | 2xken-v1-evA-01.pth, three held-out frames, per-channel grid, worst of |
| MG103 | 1e-05 | % | worst_of | gross_error_share | measured | WoEiCS_2x(1).pth, three held-out frames, per-channel grid, worst of th |
| MG104 | 0 | % | worst_of | gross_error_share | measured | 1x-AnimeUndeint-Compact(1).pth, three held-out frames, per-channel gri |
| MG105 | 0 | % | worst_of | gross_error_share | measured | 1x-BleedOut-Compact.pth, three held-out frames, per-channel grid, wors |
| MG106 | 0.02513 | % | worst_of | gross_error_share | measured | 1x-BroadcastToStudio_Compact(1).pth, three held-out frames, per-channe |
| MG107 | 0 | % | worst_of | gross_error_share | measured | 1x-Dotzilla-Compact.pth, three held-out frames, per-channel grid, wors |
| MG108 | 0.09785 | % | worst_of | gross_error_share | measured | 1x-Epsilon-one-compact(3).pth, three held-out frames, per-channel grid |
| MG109 | 0.02875 | % | worst_of | gross_error_share | measured | realesr-animevideov3(1).pth, three held-out frames, per-channel grid,  |
| MG110 | 0.00134 | % | worst_of | gross_error_share | measured | 2x-sudo-UltraCompact(1).pth, three held-out frames, per-channel grid,  |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/model-prelu.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 1.69556 | x | max | slope | measured | all 17 PReLU tensors of the 2x Futsuu model |
| R002 | -1.38866 | x | min | slope | measured | all 17 PReLU tensors of the 2x Futsuu model |
| R003 | 1.62437 | x | median | slope | measured | all 17 PReLU tensors of the 2x Futsuu model |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/peak-look.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| P001 | 16.9 | levels | max | peak | measured | bd_violet20s.mkv, 7 spread frames (held out of the 8 calibration frame |
| P002 | 0.01461 | % | worst_of | share | measured | bd_violet20s.mkv, 7 spread frames (held out of the 8 calibration frame |
| P003 | 19 | count | max | blob | measured | bd_violet20s.mkv, 7 spread frames (held out of the 8 calibration frame |
| P004 | 4 | count | min | blob | measured | bd_violet20s.mkv, 7 spread frames (held out of the 8 calibration frame |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/prelu-form-third-model.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PF016 | 2.3 | ms | median |  | measured | 16 held-out frames (8 per BD cut; Violet/Chainsaw, 480x270) |
| PF017 | 2.21 | ms | median |  | measured | 16 held-out frames (8 per BD cut; Violet/Chainsaw, 480x270) |
| PF018 | 3.14 | ms | median |  | measured | 16 held-out frames (8 per BD cut; Violet/Chainsaw, 480x270) |
| PF019 | 3.04 | ms | median |  | measured | 16 held-out frames (8 per BD cut; Violet/Chainsaw, 480x270) |
| PF020 | 1.4783 | % | worst_of |  | measured | 16 held-out frames (8 per BD cut; Violet/Chainsaw, 480x270) |
| PF021 | 0.67298 | % | worst_of |  | measured | 16 held-out frames (8 per BD cut; Violet/Chainsaw, 480x270) |
| PF022 | 0 | % | worst_of |  | measured | 16 held-out frames (8 per BD cut; Violet/Chainsaw, 480x270) |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/prelu-form.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| PF001 | 45.22 | ms | median | frame_time | measured | eval/v1 frame, the timing loop input |
| PF002 | 33.71 | ms | median | frame_time | measured | eval/v1 frame, the timing loop input |
| PF003 | 41.29 | ms | median | frame_time | measured | eval/v1 frame, the timing loop input |
| PF004 | 31.57 | ms | median | frame_time | measured | eval/v1 frame, the timing loop input |
| PF005 | 165.93 | ms | median | frame_time | measured | eval/v1 frame, the timing loop input |
| PF006 | 124.65 | ms | median | frame_time | measured | eval/v1 frame, the timing loop input |
| PF007 | 0.04602 | % | worst_of | picture | measured | 16 held-out frames, 8 per BD cut, t=1/4/6/9/11/14/16/19 s |
| PF008 | 0.0306 | % | worst_of | picture | measured | 16 held-out frames, 8 per BD cut, t=1/4/6/9/11/14/16/19 s |
| PF009 | 0.0318 | % | worst_of | picture | measured | 16 held-out frames, 8 per BD cut, t=1/4/6/9/11/14/16/19 s |
| PF010 | 0.06647 | % | worst_of | picture | measured | 16 held-out frames, 8 per BD cut, t=1/4/6/9/11/14/16/19 s |
| PF011 | 0.00012 | % | worst_of | picture | measured | the same 16 frames upscaled 2x with lanczos (no native 4K cut in the l |
| PF012 | 0.0003 | % | worst_of | picture | measured | the same 16 frames upscaled 2x with lanczos (no native 4K cut in the l |
| PF013 | 49.08 | ms | median |  | measured | 52 frames of bd_violet20s through backend/rve-backend.py, null sink, r |
| PF014 | 39.24 | ms | median |  | measured | the same 52 frames and settings, the rewritten plan swapped in |
| PF015 | 0.01767 | % | worst_of |  | measured | the ffv1 pair of the same 52 frames, base against form A |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/rrdb-scope.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| RB001 | 18.36 | TFLOP | single |  | measured | 2x-sudo-RealESRGAN(1).pth, one 1920x1080 frame, LR-resolution body |
| RB002 | 30.51 | TFLOP | single |  | measured | 2x_Pooh_RPLKSR_Candidate_1_387k.pth, one 1920x1080 frame, LR-resolutio |
| RB003 | 20.76 | TFLOP | single |  | measured | 2x-UniScale-CartoonRestore-lite.pth, one 1920x1080 frame, LR-resolutio |
| RB004 | 69.22 | TFLOP | single |  | measured | 2x-AnimeSharpV3.pth, one 1920x1080 frame, LR-resolution body |
| RB005 | 14.2 | min | single |  | measured | one trtexec build of 2x-sudo-RealESRGAN at opt-5 |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/span-app.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| AB001 | 73.36 | ms | median | frame_time | measured | bd_violet20s, null sink, rounds 1-1 of one session, arms interleaved |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/startup-split-crops.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| SC001 | 9.79 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| SC002 | 2.38 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| SC003 | 5.84 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |
| SC004 | 1.28 | s | single |  | measured | bd_violet20s.mkv, one cold backend process, int8 arm, null sink |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/trt-int8-calibrated.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| TI001 | 46.8535 | ms | mean |  | measured | the 25 fused layers of the fp16 engine |
| TI002 | 38.8674 | ms | mean |  | measured | the 60 layers of the calibrated int8 engine |
| TI003 | 38.8748 | ms | mean |  | measured | the 60 layers of the min-max calibrated int8 engine |
| TI004 | 60 | count | single |  | measured | the 60 layers of the int8 engine |
| TI005 | 25 | count | single |  | measured | the 25 layers of the fp16 engine |
| TI006 | 1.20547 | x | mean |  | assumed | the 25 fused layers of the fp16 engine |
| TI007 | 1.20524 | x | mean |  | assumed | the 25 fused layers of the fp16 engine |
| TI008 | 193.496 | s | single |  | measured | the build of the fp16 engine |
| TI009 | 170.854 | s | single |  | measured | the build of the int8-entropy engine |
| TI010 | 167.876 | s | single |  | measured | the build of the int8-minmax engine |
| TI011 | 5.8521 | levels | max | max_codes | measured | eval_csm.rgb (sha held-out), held out from calibration |
| TI012 | 0 | % | single | share_gt8_pct | measured | eval_csm.rgb (sha held-out), held out from calibration |
| TI013 | 51.5736 | dB | single | psnr_db | measured | eval_csm.rgb (sha held-out), held out from calibration |
| TI014 | 0.5252 | levels | mean | mean_codes | measured | eval_csm.rgb (sha held-out), held out from calibration |
| TI015 | 10.0854 | levels | max | max_codes | measured | eval_csm.rgb (sha held-out), held out from calibration |
| TI016 | 0.0003 | % | single | share_gt8_pct | measured | eval_csm.rgb (sha held-out), held out from calibration |
| TI017 | 45.241 | dB | single | psnr_db | measured | eval_csm.rgb (sha held-out), held out from calibration |
| TI018 | 1.0914 | levels | mean | mean_codes | measured | eval_csm.rgb (sha held-out), held out from calibration |
| TI019 | 91.1426 | levels | max | max_codes | measured | eval_violet.rgb (sha held-out), held out from calibration |
| TI020 | 1.0715 | % | single | share_gt8_pct | measured | eval_violet.rgb (sha held-out), held out from calibration |
| TI021 | 39.3431 | dB | single | psnr_db | measured | eval_violet.rgb (sha held-out), held out from calibration |
| TI022 | 0.801 | levels | mean | mean_codes | measured | eval_violet.rgb (sha held-out), held out from calibration |
| TI023 | 20.8557 | levels | max | max_codes | measured | eval_violet.rgb (sha held-out), held out from calibration |
| TI024 | 0.0136 | % | single | share_gt8_pct | measured | eval_violet.rgb (sha held-out), held out from calibration |
| TI025 | 44.9497 | dB | single | psnr_db | measured | eval_violet.rgb (sha held-out), held out from calibration |
| TI026 | 1.1208 | levels | mean | mean_codes | measured | eval_violet.rgb (sha held-out), held out from calibration |
| TV001 | 48.401 | ms | median |  | measured | eval_csm.rgb, interleaved rounds 2+ in one process, three arms |
| TV002 | 38.8141 | ms | median |  | measured | eval_csm.rgb, interleaved rounds 2+ in one process, three arms |
| TV003 | 27.0509 | ms | median |  | measured | eval_csm.rgb, interleaved rounds 2+ in one process, three arms |
| TV004 | 1.43485 | x | median |  | derived | eval_csm.rgb, interleaved rounds 2+ in one process, three arms |
| TV005 | 1.78926 | x | median |  | derived | eval_csm.rgb, interleaved rounds 2+ in one process, three arms |
| TV006 | 1.247 | x | median |  | derived | eval_csm.rgb, interleaved rounds 2+ in one process, three arms |
| TV007 | 5.852 | levels | max | max_codes | measured | eval_csm.rgb, held out from calibration |
| TV008 | 0 | % | single | share_gt8_pct | measured | eval_csm.rgb, held out from calibration |
| TV009 | 51.574 | dB | single | psnr_db | measured | eval_csm.rgb, held out from calibration |
| TV010 | 5.79 | levels | max | max_codes | measured | eval_csm.rgb, held out from calibration |
| TV011 | 0 | % | single | share_gt8_pct | measured | eval_csm.rgb, held out from calibration |
| TV012 | 49.864 | dB | single | psnr_db | measured | eval_csm.rgb, held out from calibration |
| TV013 | 91.143 | levels | max | max_codes | measured | eval_violet.rgb, held out from calibration |
| TV014 | 1.07149 | % | single | share_gt8_pct | measured | eval_violet.rgb, held out from calibration |
| TV015 | 39.343 | dB | single | psnr_db | measured | eval_violet.rgb, held out from calibration |
| TV016 | 17.618 | levels | max | max_codes | measured | eval_violet.rgb, held out from calibration |
| TV017 | 0.008942 | % | single | share_gt8_pct | measured | eval_violet.rgb, held out from calibration |
| TV018 | 49.358 | dB | single | psnr_db | measured | eval_violet.rgb, held out from calibration |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/trt-reference.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.109 | % | worst_of | share | measured | the 13 worst reuses of Chainsaw 20 s, TRT reference |
| R002 | 0.08 | % | worst_of | share | measured | the 13 worst reuses of Chainsaw 20 s, TRT reference |
| R003 | 0.216 | % | worst_of | share | measured | the 13 worst reuses of Violet 20 s, TRT reference |
| R004 | 0.081 | % | worst_of | share | measured | the 13 worst reuses of Violet 20 s, TRT reference |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/violet-calibration-fix.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.12727 | % | worst_of | share | measured | the 480 frames of Violet 20 s, int8 forced with the SPREAD calibration |
| R002 | 3 | frames | sum | count | measured | the 480 frames of Violet 20 s, int8 forced with the SPREAD calibration |
| R003 | 24 | frames | sum | count | measured | one 1080p frame (the fallback calibration) |
| R004 | 7.31 | x | median | factor | measured | the 480 frames of Violet 20 s, int8 forced with the SPREAD calibration |

### `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/records/violet-int8-forced.jsonl`

| id | value | unit | statistic | of | tier | population |
|---|---|---|---|---|---|---|
| R001 | 0.56613 | % | worst_of | share | measured | the 480 frames of Violet Evergarden 20 s, int8 FORCED under the channe |
| R002 | 372 | frames | sum | count | measured | the 480 frames of Violet Evergarden 20 s, int8 FORCED under the channe |
| R003 | 1.55 | x | single | speedup | measured | the 480 frames of Violet Evergarden 20 s, int8 FORCED under the channe |
| R004 | 4.42 | ms | mean | time | measured | the 480 frames of Violet Evergarden 20 s, int8 FORCED under the channe |

## Claims

The legacy corpus (`harness/docs/claims-*.txt`): names, values and the session that measured them. These are the lines the migrate gate reports on, not record-backed claims.

| name | value | unit | session | source:line |
|---|---|---|---|---|
| `F_total_s` | 65.4 | s | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:264` |
| `acceptance_bar` | 0.1 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:32` |
| `adv_chainsaw_comp` | 0.022 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:10` |
| `adv_violet_comp` | 0.165 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:15` |
| `adv_violet_engine` | 0.058 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:14` |
| `app_engine_ms` | 46.4 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:47` |
| `app_engine_ms` | 46.4 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:110` |
| `app_engine_tiled` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:146` |
| `app_frame_ms` | 45.36 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:148` |
| `app_gate_overspend` | 23.42 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:120` |
| `app_head_fused` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:186` |
| `app_inference_1080` | 35.85 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:147` |
| `app_kill_overspend` | 16.2 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:118` |
| `app_supports` | 0 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:184` |
| `archivist_convs` | 18 | x | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:22` |
| `archivist_feat` | 48 | ch | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:21` |
| `bias_mean_body` | 2.11 | % | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:21` |
| `body_4k_idle` | 240.51 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:131` |
| `body_4k_nvenc` | 259.74 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:135` |
| `body_4k_share` | 0.11579 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:138` |
| `body_app_share` | 0 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:122` |
| `body_before` | 2.876 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:27` |
| `body_before_1080` | 3.53381 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:34` |
| `body_before_512` | 1.27525 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:35` |
| `body_built` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:191` |
| `body_cert_fused` | 0.0082 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:233` |
| `body_cert_share` | 0.00832 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:212` |
| `body_idle_ms` | 60.41 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:53` |
| `body_ms` | 56.56 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:48` |
| `body_ms_app_base` | 48.55 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:114` |
| `body_nvenc_ms` | 69.03 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:57` |
| `body_per_launch` | 2.771 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:26` |
| `body_rolled_ms` | 48.55 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:159` |
| `body_share_1080` | 0 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:41` |
| `body_share_256` | 0 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:39` |
| `body_share_512` | 0 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:40` |
| `body_vs_app` | 0.82 | x | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:49` |
| `body_vs_app` | 0.953 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:115` |
| `body_vs_app_median_ratio` | 0.962 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:117` |
| `body_vs_app_unrolled` | 0.82 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:112` |
| `body_vs_engine_share` | 1e-05 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:42` |
| `body_vs_image_scale` | 28.3 | x | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:23` |
| `breakeven_min_ht` | 5.6 | min | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:269` |
| `breakeven_min_now` | 16.2 | min | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:267` |
| `breakeven_rendered` | 47.8 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:5` |
| `build_cost_s` | 0.85 | s | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:263` |
| `build_error` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:185` |
| `c10_comp` | 0.011 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:11` |
| `calib_frames_prod` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:253` |
| `calibration_gap` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:250` |
| `ceiling_body_ms` | 30.4 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:164` |
| `ceiling_cycle_ms` | 43.7 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:166` |
| `ceiling_ratio` | 1.062 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:168` |
| `certify_line` | 0.00823 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:192` |
| `chainsaw_composition` | 0.01 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:9` |
| `chainsaw_engine` | 0.009 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:8` |
| `comp_d1_chainsaw` | 0.002 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:277` |
| `comp_d1_violet` | 0.104 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:279` |
| `comp_d2_chainsaw` | 0.39 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:278` |
| `comp_d2_violet` | 0.166 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:280` |
| `comp_single_frame` | 0.116 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:254` |
| `comp_single_violet` | 0.377 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:256` |
| `comp_spread_frame` | 0.006 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:255` |
| `comp_spread_violet` | 0.05 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:257` |
| `composition_share` | 0.017 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:25` |
| `contig_head_gain` | -0.3 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:86` |
| `cross_instrument_vs` | 0.631 | x | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:51` |
| `cycle_idle_ms` | 56.82 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:92` |
| `cycle_nvenc_ms` | 64.24 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:95` |
| `delivered_fp16_ms` | 46.92 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:195` |
| `delivered_frames` | 24 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:193` |
| `delivered_int8_ms` | 96.88 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:194` |
| `delivered_median` | 1 | levels | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:200` |
| `delivered_peak` | 24 | levels | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:199` |
| `delivered_ratio` | 0.484 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:196` |
| `delivered_share` | 0.07592 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:198` |
| `depth_ratio_chainsaw` | 195 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:281` |
| `depth_ratio_violet` | 1.6 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:283` |
| `dequant_block256` | 1.57 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:91` |
| `dequant_fused` | 4 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:29` |
| `design_floor_ms` | 29.9 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:174` |
| `design_ratio` | 1.548 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:176` |
| `dot_floor_ms` | 1.9 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:157` |
| `dram_write_bytes` | 184.6 | MB | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:46` |
| `dram_write_bytes_b` | 184.6 | MB | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:47` |
| `engine_4k_idle` | 186.14 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:130` |
| `engine_4k_nvenc` | 198.68 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:134` |
| `engine_idle_ms` | 80.47 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:8` |
| `engine_idle_ms` | 79.86 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:52` |
| `engine_ms_other` | 56.3 | ms | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:52` |
| `engine_ms_violet` | 51.4 | ms | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:51` |
| `engine_nvenc_ms` | 91.91 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:12` |
| `engine_nvenc_ms` | 91.65 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:56` |
| `engine_share` | 0.006 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:24` |
| `engine_vs_torch` | 0 | % | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:24` |
| `fixed_costs_ms` | 16.1 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:66` |
| `four_x_out_of_scope` | 1 | x | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:41` |
| `fp16_window_ms` | 51.06 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:208` |
| `fused_head_ms` | 1.71 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:230` |
| `futsuu_convs` | 18 | x | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:9` |
| `futsuu_feat` | 64 | ch | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:8` |
| `futsuu_ratio` | 1.489 | x | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:11` |
| `futsuu_scale` | 2 | x | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:10` |
| `futsuu_short` | -3.45 | ms | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:28` |
| `gate_excess` | 3.34 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:64` |
| `gate_margin` | -0.78 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:98` |
| `gate_margin_nvenc` | -1.28 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:103` |
| `gate_share` | 0.005 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:23` |
| `gather_ms` | 1.06 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:158` |
| `head_codes_differ` | 98.34 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:36` |
| `hop_floor_ms` | 1.037 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:172` |
| `hop_ms` | 1.753 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:213` |
| `hop_tops` | 87.2 | TOPS | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:214` |
| `int8_idle_ms` | 54.03 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:9` |
| `int8_nvenc_ms` | 61.06 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:13` |
| `int8_vs_engine` | 4e-05 | % | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:22` |
| `int8_vs_torch` | 1e-05 | % | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:23` |
| `int8_window_ms` | 46.52 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:209` |
| `int8_window_ms2` | 42.75 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:232` |
| `kernel_regs` | 241 | regs | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:22` |
| `kernel_vs_sim_chainsaw` | 1.71 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:246` |
| `kernel_vs_sim_violet` | 1.69 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:248` |
| `kill_excess` | -9.13 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:62` |
| `kill_overspend2` | 8.3 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:162` |
| `margin_chainsaw` | 18.6 | pp | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:6` |
| `modernspan_convs` | 0 | x | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:23` |
| `net_24min_ht` | 213.7 | s | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:273` |
| `net_24min_now` | 31.8 | s | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:271` |
| `nvenc_cost_engine` | 14.22 | % | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:17` |
| `nvenc_cost_int8` | 13.01 | % | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:19` |
| `pass_rate` | 0.6 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:16` |
| `peak_tops` | 147.4 | TOPS | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:171` |
| `peak_value` | 7 | levels | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:42` |
| `pipeline_median` | 1.08 | levels | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:12` |
| `pipeline_peak` | 7 | levels | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:11` |
| `pipeline_share` | 1.87 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:30` |
| `pipeline_share` | 0 | % | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:9` |
| `pipeline_violet_4k` | 0.03065 | % | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:16` |
| `prelu_fuse_fp16_ms` | 1.522 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:89` |
| `prelu_fuse_fp32_ms` | 12.818 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:90` |
| `prelu_fuse_loss` | 9 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:84` |
| `prelu_passes_ms` | 3.632 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:85` |
| `probe_admitted` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:150` |
| `probe_bug_c2` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:293` |
| `probe_cost_s` | 64.6 | s | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:262` |
| `probe_independent` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:227` |
| `probe_oom` | 1 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:142` |
| `probe_real_chainsaw` | 0.116 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:239` |
| `probe_real_same_cal_chainsaw` | 0.006 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:244` |
| `probe_real_same_cal_violet` | 0.05 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:245` |
| `probe_real_violet` | 0.377 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:241` |
| `probe_served` | 0 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:151` |
| `probe_sim_chainsaw` | 0.01 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:238` |
| `probe_sim_violet` | 0.084 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:240` |
| `quant_phase_ms` | 4.01 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:210` |
| `quant_phase_where_ms` | 9.91 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:211` |
| `quantise_fused` | 0.49 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:28` |
| `ratio_4k_idle` | 0.774 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:132` |
| `ratio_4k_nvenc` | 0.765 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:136` |
| `ratio_idle` | 1.489 | x | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:10` |
| `ratio_idle` | 1.322 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:54` |
| `ratio_idle2` | 1.411 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:93` |
| `ratio_nvenc` | 1.505 | x | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:14` |
| `ratio_nvenc` | 1.328 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:58` |
| `ratio_nvenc2` | 1.428 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:96` |
| `ratio_rolled` | 0.962 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:160` |
| `ratio_violet_4k` | 0.552 | x | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:18` |
| `realesr_feat` | 64 | ch | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:14` |
| `realesr_ratio` | 1.363 | x | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:16` |
| `realesr_scale` | 4 | x | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:15` |
| `realesr_share` | 0.00058 | % | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:18` |
| `realesr_short` | 1.7 | ms | stage5 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage5.txt:30` |
| `render_engine_ms` | 46.47 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:187` |
| `render_frames` | 220 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:139` |
| `render_inference` | 70.7 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:141` |
| `render_ms` | 120.18 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:140` |
| `render_peak_epilogue` | 26 | levels | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:223` |
| `render_share_epilogue` | 0.07024 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:222` |
| `render_share_prologue` | 0.07592 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:224` |
| `reuse_chainsaw` | 66.4 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:4` |
| `routing_margin` | 14.13 | pp | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:18` |
| `save_per_frame_ms` | 8.45 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:266` |
| `seg_body_ms` | 43.851 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:77` |
| `seg_dequant_ms` | 2.32 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:78` |
| `seg_head_ms` | 5.272 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:75` |
| `seg_quant_ms` | 1.603 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:76` |
| `seg_residual_ms` | 1.708 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:81` |
| `seg_sum_ms` | 57.754 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:82` |
| `seg_tailconv_ms` | 2.258 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:79` |
| `seg_upsampler_ms` | 0.742 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:80` |
| `separate_head_ms` | 4.01 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:231` |
| `shortfall_idle` | -3.45 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:32` |
| `shortfall_nvenc` | -4.59 | ms | stage2 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage2.txt:34` |
| `sim_median` | 1.23 | levels | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:14` |
| `sim_peak` | 8 | levels | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:13` |
| `sim_violet_4k` | 0.0555 | % | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:17` |
| `simulation_share` | 0 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:31` |
| `simulation_share` | 0 | % | stage1 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage1.txt:10` |
| `superseded_ratio` | 0.631 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:123` |
| `tail_nhwc_gain` | -0.2 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:83` |
| `tap_rolled_ms` | 2.198 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:155` |
| `tap_stages2_ms` | 2.497 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:156` |
| `tap_static_ms` | 2.919 | ms | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:154` |
| `tiles_share` | 0.071 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:17` |
| `tops_bm128_capped` | 67.6 | TOPS | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:11` |
| `tops_bm256` | 77.6 | TOPS | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:12` |
| `triangle_bound` | 0.067 | % | example | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/docs/claims-example.txt:56` |
| `verdict_chainsaw` | 0 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:291` |
| `verdict_depth_worst` | 2 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:286` |
| `verdict_violet` | 0 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:292` |
| `violet_comp` | 0.17 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:13` |
| `violet_engine` | 0.057 | % | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:12` |
| `wrapper_model` | 0 | x | stage4 | `/home/jorj/Загрузки/projects/REAL-Video-Enhancer/harness/model/esrgan-compact/docs/claims-int8-stage4.txt:183` |

## What this document does not tell you

- whether a population label is true (the item-set hash is checked, the human label is not)
- whether the item set is the one the decision needs
- whether a cost model is complete
- free-text arithmetic in the legacy claims files

A green check is a floor, not a ceiling.
